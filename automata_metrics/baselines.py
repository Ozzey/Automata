"""Baseline detectors evaluated against the timed-automata metrics on the same executions.

Every baseline receives the recorded signals of the execution and of the scenario's
single successful reference (the supervised baseline additionally receives labels, see
below), but not the task specification that the proposed metrics also receive: no
baseline uses the proposed automata, task specifications, phase templates, or event
detectors. Each
gives every execution an anomaly score (higher = more likely failed):

  one reference
    dtw_all        DTW distance to the reference over all recorded signals
    euc_all        mean pointwise Euclidean distance to the reference over all signals
    duration       |log(T / T_ref)|, the log ratio of the execution's and the reference's durations
    hmm_hellinger  HMM distance (Azzalini et al., "HMMs for anomaly detection in autonomous
                   robots" -- AAMAS 2020): one HMM per run, states matched by the Hellinger
                   distance of their emissions, distance = stationary-weighted emission and
                   transition Hellinger distances
    anoda          timed-automaton conformance (ANODA, Maier, "Identification of timed behavior
                   models for diagnosis in production systems", PhD thesis 2015) with its own,
                   task-agnostic event abstraction: the reference's ANODA_COMPONENTS principal
                   components, each quantised at the reference's tertiles; an event is a change
                   of the quantised vector held for at least MIN_DWELL steps; the automaton of
                   the reference is the chain of these states with their durations. The
                   abstraction settings (components 2/3/5/8, dwell 2/3/5, timing band x2 or x3)
                   were chosen on the development scenario s01 only, as the thresholds are
  labelled scenario 1 (all executions of the development scenario s01, both outcomes)
    pca_svm        PCA + linear SVM on the resampled signals (Rodriguez et al., "Failure
                   detection in assembly: force signature analysis" -- CASE 2010)

Protocol. Test set: every execution except the scenario's reference, as for the automata
metrics. Per task: AUROC (threshold-free) and accuracy. For accuracy, one threshold per
method is chosen on the development scenario s01 (the value with the highest mean per-task
accuracy over all multi-scenario tasks) and applied unchanged to the held-out scenarios
s02/s03, the protocol of the automata metrics, whose thresholds tau_k are fixed in the
configuration. pca_svm uses its own decision boundary.

Signals. Every recorded signal that is present and non-constant in the scenario's
reference (never ``controller_phase``) is shifted and scaled by the reference's mean and
standard deviation (floor 1e-3) and resampled to N_STEPS steps over normalised time.

Determinism. hmmlearn fits use fixed ``random_state``; PCA uses the exact SVD and the SVM a
fixed ``random_state``.

numpy, pandas and scipy suffice for the distance baselines and ANODA; the HMM and the SVM
need the ``baselines`` extra (hmmlearn, scikit-learn; numba is optional and only
accelerates DTW).
"""
from __future__ import annotations

import logging
import warnings
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import Execution
from .evaluation import _auc

BAND = 10                # Sakoe-Chiba band of DTW, in resampled steps
N_STEPS = 100            # resampled length of every sequence
STD_FLOOR = 1e-3         # floor of the reference's per-signal standard deviation
ANODA_COMPONENTS = 2     # principal components of the reference used by the ANODA event abstraction
MIN_DWELL = 3            # minimum steps an ANODA symbol must hold to count as a state
ANODA_TIMING = (0.5, 2.0)  # a state duration outside this ratio of the reference duration is a timing violation
BASE_SEED = 0
SKIP_COLUMNS = {"execution_id", "time", "controller_phase"}

# (key, display name, information budget, BibTeX key); the order is the order of the paper's table.
METHODS: list[tuple[str, str, str, str | None]] = [
    ("duration", "Duration ratio", "one reference", None),
    ("dtw_all", "DTW (all signals)", "one reference", None),
    ("euc_all", "Euclidean (all signals)", "one reference", None),
    ("hmm_hellinger", "HMM distance (Azzalini et al.)", "one reference", "Azzalini2020HMM"),
    ("anoda", "Timed-automaton conformance (ANODA)", "one reference", "Maier2015Thesis"),
    ("pca_svm", "PCA + SVM (Rodriguez et al.)", "labelled scenario 1", "Rodriguez2010Force"),
]
BASELINES = [m[0] for m in METHODS]
# M1 and M6 coincide under the 0/1 label similarity used in all experiments: one row.
OURS: list[tuple[str, str]] = [("M1", "$M_1$/$M_6$ state correspondence/structural"), ("M2", "$M_2$ symbolic label"),
                               ("M3", "$M_3$ timing"), ("M4", "$M_4$ physical feature"), ("M5", "$M_5$ transition and guard"),
                               ("M7", "$M_7$ composite"), ("M8", "$M_8$ composite, learned weights")]
# The paper's baseline table reports the composite M7 alone; every metric stays in baseline_summary.csv.
TABLE_OURS: tuple[str, ...] = ("M7",)


# ---------------------------------------------------------------- sequences
@dataclass
class RunSequence:
    """One execution, reference-normalised: X all signals, (N_STEPS, d)."""

    execution_id: str
    trial: int
    outcome: str
    is_reference: bool
    X: np.ndarray
    T: float = float("nan")   # duration of the execution, s


@dataclass
class ScenarioSequences:
    """The executions of one scenario, sorted by trial."""

    key: tuple[str, str, str]
    columns: list[str]
    executions: list[RunSequence] = field(default_factory=list)

    @property
    def reference(self) -> RunSequence:
        return next(e for e in self.executions if e.is_reference)

    @property
    def test(self) -> list[RunSequence]:
        """Every execution except the reference."""
        return [e for e in self.executions if not e.is_reference]


def _resample(frame: pd.DataFrame, columns: list[str], steps: int) -> np.ndarray:
    x = frame[columns].to_numpy(float)
    t, grid = np.linspace(0, 1, len(frame)), np.linspace(0, 1, steps)
    return np.stack([np.interp(grid, t, x[:, k]) for k in range(x.shape[1])], 1)


def prepare_scenario(executions: Sequence[Execution], steps: int = N_STEPS) -> ScenarioSequences:
    """Reference-normalised, resampled sequences of every execution of one scenario.

    Channels are the signals present and non-constant in the reference; an execution
    missing one of them is left out (reported on stdout)."""
    executions = sorted(executions, key=lambda e: e.trial)
    ref = next(e for e in executions if e.is_reference).read().sort_values("time")
    cols = [c for c in ref.columns if c not in SKIP_COLUMNS and ref[c].notna().all() and ref[c].std() > 1e-9]
    mu, sd = ref[cols].mean(), ref[cols].std().clip(lower=STD_FLOOR)
    out = ScenarioSequences(key=executions[0].scenario_key, columns=cols)
    for ex in executions:
        df = ref if ex.is_reference else ex.read().sort_values("time")
        if not all(c in df and df[c].notna().all() for c in cols):
            print("skip (missing channel)", ex.execution_id)
            continue
        z = (df[cols] - mu) / sd
        out.executions.append(RunSequence(
            execution_id=ex.execution_id, trial=ex.trial, outcome=ex.outcome, is_reference=ex.is_reference,
            X=_resample(z, cols, steps).astype(np.float32),
            T=float(df["time"].iloc[-1] - df["time"].iloc[0])))
    return out


# ---------------------------------------------------------------- DTW (numba if installed, else pure numpy)
def _dtw_python(a: np.ndarray, b: np.ndarray, band: int) -> float:
    n, m = a.shape[0], b.shape[0]
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).astype(np.float64).tolist()
    inf = float("inf")
    prev = [0.0] + [inf] * m
    for i in range(1, n + 1):
        row = [inf] * (m + 1)
        for j in range(max(1, i - band), min(m, i + band) + 1):
            row[j] = cost[i - 1][j - 1] + min(prev[j], prev[j - 1], row[j - 1])
        prev = row
    return prev[m] / (n + m)


try:
    import numba

    @numba.njit(cache=True)
    def _dtw_numba(a, b, band):  # pragma: no cover - compiled
        n, m = a.shape[0], b.shape[0]
        D = np.full((n + 1, m + 1), np.inf)
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(max(1, i - band), min(m, i + band) + 1):
                c = np.sqrt(np.sum((a[i - 1] - b[j - 1]) ** 2))
                D[i, j] = c + min(D[i - 1, j], D[i - 1, j - 1], D[i, j - 1])
        return D[n, m] / (n + m)
except ImportError:  # numba is optional
    _dtw_numba = None


def dtw_distance(a: np.ndarray, b: np.ndarray, band: int = BAND) -> float:
    """Banded DTW between (n, d) and (m, d) sequences, Euclidean local cost, normalised by n + m
    (the distance of the one-reference baselines)."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if _dtw_numba is not None:
        return float(_dtw_numba(a, b, band))
    return _dtw_python(a, b, band)


# ---------------------------------------------------------------- ANODA with its own event abstraction
def edit_distance(a: Sequence, b: Sequence) -> float:
    """Unit-cost Levenshtein distance between two symbol sequences."""
    D = np.zeros((len(a) + 1, len(b) + 1))
    D[:, 0], D[0, :] = range(len(a) + 1), range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return float(D[-1, -1])


@dataclass
class EventAbstraction:
    """Task-agnostic events learned from the reference alone: projection on its principal
    components and quantisation at its tertiles."""

    mean: np.ndarray
    components: np.ndarray
    cuts: np.ndarray            # (n_components, 2) tertiles of the reference's projections

    @classmethod
    def from_reference(cls, x: np.ndarray, n_components: int = ANODA_COMPONENTS) -> "EventAbstraction":
        mean = x.mean(0)
        _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
        comp = vt[: min(n_components, vt.shape[0])]
        proj = (x - mean) @ comp.T
        return cls(mean, comp, np.quantile(proj, [1 / 3, 2 / 3], axis=0).T)

    def states(self, x: np.ndarray, min_dwell: int = MIN_DWELL) -> list[tuple[tuple[int, ...], int]]:
        """The run as a chain of (symbol, duration in steps): a symbol is the vector of tertile
        indices; changes held for fewer than min_dwell steps are merged into the preceding state."""
        proj = (x - self.mean) @ self.components.T
        sym = [tuple(int(np.searchsorted(self.cuts[k], v)) for k, v in enumerate(row)) for row in proj]
        runs: list[list] = []
        for s_ in sym:
            if runs and runs[-1][0] == s_:
                runs[-1][1] += 1
            else:
                runs.append([s_, 1])
        merged: list[list] = []
        for s_, n in runs:
            if merged and (n < min_dwell or merged[-1][0] == s_):
                merged[-1][1] += n
            else:
                merged.append([s_, n])
        return [(s_, n) for s_, n in merged]


def anoda_score(abstraction: EventAbstraction, reference: np.ndarray, run: np.ndarray,
                timing: tuple[float, float] = ANODA_TIMING) -> float:
    """ANODA conformance of a run against the reference automaton (the chain of the reference's
    states): symbol edit distance normalised by the reference length, plus the fraction of
    matched states whose duration is outside timing x the reference duration. 0 = conforms."""
    ref, test = abstraction.states(reference), abstraction.states(run)
    a, b = [s_ for s_, _ in test], [s_ for s_, _ in ref]
    pairs, j = [], 0
    for i, s_ in enumerate(a):
        while j < len(b) and b[j] != s_:
            j += 1
        if j < len(b):
            pairs.append((i, j))
            j += 1
    lo, hi = timing
    viol = [not (lo * ref[jj][1] <= test[ii][1] <= hi * ref[jj][1]) for ii, jj in pairs]
    return edit_distance(a, b) / max(1, len(b)) + (float(np.mean(viol)) if viol else 1.0)


# ---------------------------------------------------------------- HMM distance (Azzalini et al. 2020)
def _fit_hmm(seqs: list[np.ndarray], n: int, seed: int):
    from hmmlearn.hmm import GaussianHMM

    X = np.concatenate(seqs).astype(np.float64)
    # hmmlearn 0.3.x does not apply min_covar in the M-step (only covars_prior), so fitted
    # variances can fall below 1e-2. Enforcing a 1e-2 floor was tested and changes little: with
    # ~20 reference-normalised signals the emission Hellinger term saturates near 1 either way,
    # and hmm_distance then equals 0.5 (emission 1, transition 0) for ~18% of executions.
    h = GaussianHMM(n_components=n, covariance_type="diag", n_iter=60, min_covar=1e-2, random_state=seed)
    h.fit(X, [len(s) for s in seqs])
    if not (np.isfinite(h.startprob_).all() and np.isfinite(h.transmat_).all() and np.isfinite(h.means_).all()):
        raise ValueError("degenerate HMM")
    h.score(X[: len(seqs[0])])
    return h


def fit_hmm(seqs: list[np.ndarray], n: int, seed: int = 0):
    """Diagonal Gaussian HMM; on a degenerate fit retry with another seed, then with fewer states."""
    for n_, s_ in [(n, seed), (n, seed + 1), (max(2, n // 2), seed), (2, seed)]:
        try:
            return _fit_hmm(seqs, n_, s_)
        except Exception:
            continue
    raise ValueError("no HMM could be fitted")


def bic_hmm(seq: np.ndarray, states: range = range(2, 7)):
    """The HMM of one run with the number of states chosen by BIC: (model, n_states)."""
    best = None
    for n in states:
        try:
            h = fit_hmm([seq], n)
        except Exception:
            continue
        d = seq.shape[1]
        p = n * (n - 1) + (n - 1) + 2 * n * d
        b = -2 * h.score(seq.astype(np.float64)) + p * np.log(len(seq))
        if best is None or b < best[0]:
            best = (b, h, n)
    if best is None:
        raise ValueError("no HMM could be fitted")
    return best[1], best[2]


def _hellinger_gauss(m1, v1, m2, v2) -> float:
    s = v1 + v2
    logbc = np.sum(0.5 * np.log(2 * np.sqrt(v1 * v2) / s) - (m1 - m2) ** 2 / (4 * s))
    return float(np.sqrt(max(0.0, 1 - np.exp(logbc))))


def _stationary(A: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(A.T)
    p = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    return p / p.sum()


def hmm_distance(h1, h2) -> float:
    """Bounded HMM distance of Azzalini et al. (AAMAS 2020): states matched by the Hellinger
    distance of their Gaussian emissions (Hungarian assignment), then the stationary-weighted
    mean of the emission and the transition-row Hellinger distances, in [0, 1]."""
    from scipy.optimize import linear_sum_assignment

    n = h1.n_components
    v1 = np.array([np.diag(c) for c in h1.covars_])
    v2 = np.array([np.diag(c) for c in h2.covars_])
    E = np.array([[_hellinger_gauss(h1.means_[i], v1[i], h2.means_[j], v2[j]) for j in range(n)] for i in range(n)])
    r, c = linear_sum_assignment(E)
    perm = c[np.argsort(r)]
    pi = _stationary(h1.transmat_)
    A2 = h2.transmat_[np.ix_(perm, perm)]
    tr = np.sqrt(np.clip(1 - np.sum(np.sqrt(h1.transmat_ * A2), axis=1), 0, None))
    return 0.5 * float(np.sum(pi * E[np.arange(n), perm])) + 0.5 * float(np.sum(pi * tr))


# ---------------------------------------------------------------- scoring
def configure_runtime() -> None:
    """Quiet hmmlearn; call once per process."""
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")


def scenario_seed(key: tuple[str, str, str], base_seed: int = BASE_SEED) -> int:
    """Seed of one scenario, independent of the order or the process scenarios are scored in."""
    return (base_seed * 1_000_003 + zlib.crc32("/".join(key).encode())) % 2**32


def score_scenario(sc: ScenarioSequences, base_seed: int = BASE_SEED) -> pd.DataFrame:
    """Scores of every baseline except pca_svm for the test executions of one scenario.

    Columns: platform, task, scenario, execution_id, outcome, one per method."""
    np.random.seed(scenario_seed(sc.key, base_seed) % 2**32)
    ref, test = sc.reference, sc.test
    s: dict[str, dict[str, float]] = {e.execution_id: {} for e in test}
    abstraction = EventAbstraction.from_reference(ref.X)
    for e in test:
        s[e.execution_id].update(
            dtw_all=dtw_distance(e.X, ref.X), euc_all=float(np.linalg.norm(e.X - ref.X, axis=1).mean()),
            duration=float(abs(np.log(max(e.T, 1e-9) / max(ref.T, 1e-9)))),
            anoda=anoda_score(abstraction, ref.X, e.X))
    # Azzalini et al. 2020: HMM of the reference (BIC), one HMM per test run with as many states
    try:
        href, n_states = bic_hmm(ref.X)
    except ValueError:
        href, n_states = None, 0  # no reference model: every test run gets the maximal distance
    for e in test:
        try:
            if href is None:
                raise ValueError("no reference HMM")
            s[e.execution_id]["hmm_hellinger"] = hmm_distance(href, fit_hmm([e.X], n_states))
        except Exception:
            s[e.execution_id]["hmm_hellinger"] = 1.0
    platform, task, scenario = sc.key
    return pd.DataFrame([dict(platform=platform, task=task, scenario=scenario, execution_id=e.execution_id,
                              outcome=e.outcome, **s[e.execution_id]) for e in test])


def pca_svm_scores(scenarios: Mapping[tuple[str, str, str], ScenarioSequences],
                   development_scenario: str = "s01") -> dict[str, float]:
    """Rodriguez et al. (CASE 2010): standardise, PCA (5 components), linear SVM, trained on every
    execution of the development scenario of a task (both outcomes) and applied to its other
    scenarios over their common signals. Score = signed distance to the boundary (> 0: failure)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    tasks: dict[tuple[str, str], list[str]] = {}
    for platform, task, scen in scenarios:
        tasks.setdefault((platform, task), []).append(scen)
    out: dict[str, float] = {}
    for (platform, task), scens in sorted(tasks.items()):
        scens = sorted(scens)
        if len(scens) < 2 or development_scenario not in scens:
            continue
        common = sorted(set.intersection(*[set(scenarios[(platform, task, sn)].columns) for sn in scens]))

        def feats(sn: str) -> tuple[list[str], np.ndarray, np.ndarray]:
            sc = scenarios[(platform, task, sn)]
            idx = [sc.columns.index(c) for c in common]
            return ([e.execution_id for e in sc.executions], np.stack([e.X[:, idx].ravel() for e in sc.executions]),
                    np.array([e.outcome == "failure" for e in sc.executions]))

        _, Xtr, ytr = feats(development_scenario)
        if ytr.all() or not ytr.any():
            continue
        scaler = StandardScaler().fit(Xtr)
        pca = PCA(n_components=min(5, len(Xtr) - 1), svd_solver="full").fit(scaler.transform(Xtr))
        clf = LinearSVC(C=1.0, max_iter=20000, random_state=0).fit(pca.transform(scaler.transform(Xtr)), ytr)
        for sn in scens:
            if sn == development_scenario:
                continue
            ids, X, _ = feats(sn)
            out.update(zip(ids, clf.decision_function(pca.transform(scaler.transform(X))).astype(float)))
    return out


def add_automata_scores(scores: pd.DataFrame, automata_scores: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Columns auto_<M> = -S_M (higher = more likely failed) for the same executions."""
    s = automata_scores.set_index("execution_id")
    for m in metrics:
        scores[f"auto_{m}"] = scores["execution_id"].map(s[f"S_{m}"].mul(-1))
    return scores


# ---------------------------------------------------------------- evaluation
def _accuracy(score: np.ndarray, success: np.ndarray, threshold: float) -> float:
    return float(((score <= threshold) == success).mean())


def development_threshold(scores: pd.DataFrame, method: str, max_candidates: int = 4000) -> float:
    """The threshold with the highest mean per-task accuracy on the development rows of multi-scenario tasks
    (the smallest such value)."""
    frames = [g for _, g in scores[(scores["split"] == "development") & scores["multi"]].groupby(["platform", "task"])]
    cand = np.unique(np.concatenate([f[method].dropna().to_numpy() for f in frames]))
    if len(cand) > max_candidates:
        cand = np.quantile(cand, np.linspace(0, 1, max_candidates))
    return max(cand, key=lambda t: np.mean([_accuracy(f[method].to_numpy(), (f["outcome"] == "success").to_numpy(), t)
                                            for f in frames]))


def evaluate(scores: pd.DataFrame, tau: Mapping[str, float], development_scenario: str = "s01") -> pd.DataFrame:
    """Per method and task: AUROC and accuracy on the held-out scenarios (all scenarios for single-scenario
    tasks, reported apart) at the development threshold (``acc_protocol``: one threshold per baseline,
    shared by all tasks, chosen on s01) and, for the signal baselines, at a threshold chosen per task on
    that task's s01 executions (``acc_task_threshold``). Automata metrics use their fixed tau."""
    scores = scores.copy()
    scores["split"] = np.where(scores["scenario"] == development_scenario, "development", "held-out")
    n_scen = scores.groupby(["platform", "task"])["scenario"].nunique()
    scores["multi"] = scores.set_index(["platform", "task"]).index.map(n_scen).to_numpy() > 1
    methods = BASELINES + [f"auto_{m}" for m in tau if f"auto_{m}" in scores]
    rows = []
    for m in methods:
        if m.startswith("auto_"):
            th = -float(tau[m[5:]])
        elif m == "pca_svm":
            th = 0.0
        else:
            th = development_threshold(scores, m)
        for (platform, task), g in scores.groupby(["platform", "task"]):
            multi = bool(g["multi"].iloc[0])
            h = (g[g["split"] == "held-out"] if multi else g).dropna(subset=[m])
            if h.empty:
                continue
            y, a = (h["outcome"] == "success").to_numpy(), h[m].to_numpy()
            row = dict(method=m, platform=platform, task=task, single_scenario=not multi, n=len(h),
                       auroc=_auc(-a, y), threshold=th, acc_protocol=_accuracy(a, y, th), acc_task_threshold=np.nan)
            if multi and not m.startswith("auto_") and m != "pca_svm":
                d = g[g["split"] == "development"].dropna(subset=[m])
                yd, ad = (d["outcome"] == "success").to_numpy(), d[m].to_numpy()
                cand = np.unique(ad)
                tt = max(cand, key=lambda t: _accuracy(ad, yd, t)) if len(cand) else th
                row["acc_task_threshold"] = _accuracy(a, y, tt)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_task: pd.DataFrame) -> pd.DataFrame:
    """Mean per task over the multi-scenario tasks, real robot and simulation apart: one row per method;
    also the worst (``acc_protocol_min_*``) and best (``acc_protocol_max_*``) per-task held-out accuracy."""
    per = per_task[~per_task["single_scenario"]].assign(
        group=lambda f: np.where(f["platform"] == "real", "real", "sim"))
    wide = per.groupby(["method", "group"])[["auroc", "acc_protocol", "acc_task_threshold"]].mean().unstack("group")
    wide.columns = [f"{measure}_{group}" for measure, group in wide.columns]
    for stat in ("min", "max"):
        ext = per.groupby(["method", "group"])["acc_protocol"].agg(stat).unstack("group")
        for g in ext.columns:
            wide[f"acc_protocol_{stat}_{g}"] = ext[g]
    n = per.groupby(["method", "group"]).size().unstack("group")
    for g in n.columns:
        wide[f"tasks_{g}"] = n[g]
    order = [m for m in BASELINES + [f"auto_{k}" for k in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")] if m in wide.index]
    info = {k: i for k, _, i, _ in METHODS}
    wide = wide.reindex(order)
    wide.insert(0, "information", [info.get(m, "one reference (ours)") for m in wide.index])
    return wide.reset_index()


def latex_baseline_table(summary: pd.DataFrame) -> str:
    """Booktabs tabular: rows grouped under headings by information budget, the proposed metrics of
    ``TABLE_OURS`` last and marked (ours); for the real robot and simulation, mean per-task AUROC and the mean, worst, and
    best per-task held-out accuracy; the best value of every column (after rounding, ties included) in bold."""
    s = summary.set_index("method")
    groups: list[tuple[str, list[tuple[str, str]]]] = []
    for key, name, info, cite in METHODS:
        if key not in s.index:
            continue
        label = f"{name}~\\cite{{{cite}}}" if cite else name
        if not groups or groups[-1][0] != info:
            groups.append((info, []))
        groups[-1][1].append((key, label))
    groups.append(("one reference", [(f"auto_{m}", name) for m, name in OURS if m in TABLE_OURS and f"auto_{m}" in s.index]))
    shown = [k for _, rows in groups for k, _ in rows]
    columns = ["auroc_real", "auroc_sim", "acc_protocol_real", "acc_protocol_min_real", "acc_protocol_max_real",
               "acc_protocol_sim", "acc_protocol_min_sim", "acc_protocol_max_sim"]
    from .reporting import fmt

    best = {c: max(fmt(v) for v in s.loc[shown, c] if pd.notna(v)) for c in columns if c in s.columns}
    heading = {"one reference": "Baselines using the single reference (as the proposed metrics)",
               "labelled scenario 1": "Supervised baseline using the labelled executions of scenario~1"}
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             "& \\multicolumn{2}{c}{\\textbf{AUROC (mean)}} & \\multicolumn{3}{c}{\\textbf{Accuracy, real robot}}"
             " & \\multicolumn{3}{c}{\\textbf{Accuracy, simulation}} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
             "\\textbf{Method} & real & sim & mean & worst & best & mean & worst & best \\\\"]
    for g, (info, rows) in enumerate(groups):
        ours = g == len(groups) - 1
        title = "\\textbf{Proposed composite similarity (ours), single reference}" if ours else f"\\emph{{{heading[info]}}}"
        lines += ["\\midrule", f"\\multicolumn{{9}}{{l}}{{{title}}} \\\\"]
        for key, label in rows:
            cells = []
            for c in columns:
                v = s.at[key, c] if c in s.columns else np.nan
                if pd.isna(v):
                    cells.append("--")
                elif c in best and fmt(v) == best[c]:
                    cells.append(f"\\textbf{{{fmt(v)}}}")
                else:
                    cells.append(fmt(v))
            lines.append(f"\\quad {label}{' (ours)' if ours else ''} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


__all__ = [
    "BASELINES", "METHODS", "TABLE_OURS", "EventAbstraction", "ScenarioSequences", "add_automata_scores", "anoda_score",
    "configure_runtime", "dtw_distance", "edit_distance", "evaluate", "latex_baseline_table", "pca_svm_scores",
    "prepare_scenario", "score_scenario", "summarize",
]
