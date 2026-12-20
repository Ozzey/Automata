# A Common Language for Robot Task Comparison: Similarity Metrics Built on Timed Automata

**Aditya Narendra\*, Grik Tadevosyan\*, Hugo Tadashi Kussaba, Matteo Saveriano, Fares J. Abu-Dakka, Abdalla Swikir**
(\*equal contribution)

[Project page](https://ozzey.github.io/papers/automata/) ·
[Paper (PDF)](https://ozzey.github.io/papers/automata/assets/paper.pdf) ·
[In-browser calculator](https://ozzey.github.io/papers/automata/#try)

This repository holds `automata_metrics`, the code of the paper, the scripts
that regenerate its tables and figures, a sample of the dataset, and the
results.

Each execution of a robot task is turned into a timed automaton: phases become
states, detected events become transitions, clocks carry phase durations, and
every state and transition stores measured physical evidence (forces, moments,
speeds, displacements). An execution is verified by comparing its automaton
with the automaton of **one** successful reference execution of the same task,
using seven bounded distances (M1–M7) and an optional learned-weight composite
(M8). No model is trained, no video is needed, and the same input always gives
the same decision.

```
 execution (canonical Parquet dataset)
   │  preprocessing   physical units, fixed filter, tare
   ▼
 events            threshold crossings with fixed task thresholds, hysteresis, minimum duration
   │
   ▼
 phases            one state per observed phase (never fabricated)
   │
   ▼
 timed automaton   clock band delta = max(delta_min, rho d), features phi(s), signatures psi(e)
   │
   ├── reference automaton of the scenario (one successful execution)
   ▼
 M1..M7 in [0, 1]  correspondence, labels, timing, physical features, transitions, structure, composite
   │
   ▼
 S_k = exp(-d_k) >= tau   ->   success / failure
```

| Metric | Measures |
|---|---|
| M1 | State correspondence (order-preserving alignment of phase labels); the completion check of the paper |
| M2 | Phase labels over normalised time |
| M3 | Phase timing (interval overlap, weighted by timing relevance) |
| M4 | Physical features of matched phases, against fixed tolerances |
| M5 | Transitions: event types and measured evidence at the event |
| M6 | Structure (edit distance of the phase sequences) |
| M7 | Composite of M2–M6 and unmatched phases (graded score) |
| M8 | M7 components with weights learned from labeled executions (optional) |

## Install

```bash
./setup_venv.sh            # creates .venv and installs the package with test extras
source .venv/bin/activate
pytest
```

Python ≥ 3.10; dependencies: numpy, pandas, pyarrow, scipy, pyyaml, matplotlib.

The baselines of the paper's comparison (`scripts/21_baselines.py`: duration
ratio, DTW and Euclidean distances, HMM distance, ANODA conformance, PCA + SVM)
need the optional `baselines` extra (hmmlearn, scikit-learn, numba); the core
package does not:

```bash
pip install -e ".[baselines]"
```

## Quick start

```bash
scripts/run_reproduction.sh <dataset root> <output dir>   # build automata, score, tables, figures, paper elements
```

From Python:

```python
from automata_metrics import AutomatonFactory, AutomataDistance, Dataset, load_config

config = load_config()
factory = AutomatonFactory(config)
data = Dataset("<dataset root>")
ref, query = data.executions(trial=4)[0], data.executions(trial=1)[0]
result = AutomataDistance(config).compare(factory.build_execution(ref), factory.build_execution(query))
print(result.metric_scores)          # {'M1': ..., ..., 'M7': ...}
```

## Dataset sample

[`dataset_sample/`](dataset_sample) holds 460 executions of 8 of the 45 tasks,
enough to run the whole pipeline:

```bash
scripts/run_reproduction.sh dataset_sample out/
```

Its [`README.md`](dataset_sample/README.md) lists all 45 tasks and describes the
data format. The full dataset (2,800 executions, 4.8 GB) is too large for this
repository and will be released separately; its link will be added here.

## Results

[`results/`](results) holds the outputs of `scripts/run_reproduction.sh` on the
full dataset: per-execution scores, the classification and baseline tables, the
comparisons between task references, the protocol checks, the archived answers
of the vision-language judge, and the figures.

## Data format

The dataset is a
`metadata.parquet` index, one row per execution with the single reference of
every scenario marked, and Parquet shards of samples with canonical columns in
SI units, partitioned by platform and task, one row group per execution.
`automata_metrics.dataset.Dataset` reads it.

## Configuration

| File | Contents |
|---|---|
| `configs/default.yaml` | Method constants (feature names, weights alpha, lambda, beta; thresholds tau) and the default task specification |
| `configs/tasks/<platform>__<task>.yaml` | Task specification: phase events and template, event thresholds, timing tolerances, feature and guard scales, contact signal, goal source |

A task without a platform-specific file uses `configs/tasks/<task>.yaml`, else
`configs/tasks/generic.yaml`. Each automaton records the specification it was
built with (`task_spec_digest`).

## Repository layout

```
automata_metrics/      library
  dataset.py           dataset index and loading
  preprocessing.py     signals in physical units, tare
  events.py            event detection
  segmentation.py      phases, phase features phi, transition signatures psi
  builder.py           timed automaton from one trajectory
  automaton.py         automaton data model and JSON serialization
  alignment.py         order-preserving alignment and edit distance
  distances.py         M1-M7
  learned_weights.py   M8
  evaluation.py        reference comparison, classification tables, margins
  reporting.py         figures and LaTeX tables
  baselines.py         baseline detectors and their evaluation protocol (optional extra)
  task_spec.py         task specifications
  pipeline.py          execution -> automaton
configs/               method and task constants
scripts/               numbered drivers; the docstring of each script gives its inputs and outputs
tests/                 unit and end-to-end tests
dataset_sample/        460 executions of 8 tasks, with the dataset documentation
results/               outputs on the full dataset (scores, tables, figures, judge answers)
```

## License

Code: MIT ([`LICENSE`](LICENSE)). Data: CC BY 4.0.

## Citation

```bibtex
@misc{narendra2026automata,
  title  = {A Common Language for Robot Task Comparison: Similarity Metrics Built on Timed Automata},
  author = {Narendra, Aditya and Tadevosyan, Grik and Kussaba, Hugo Tadashi and Saveriano, Matteo and Abu-Dakka, Fares J. and Swikir, Abdalla},
  year   = {2026},
  note   = {Preprint, submitted to the IEEE},
  url    = {https://ozzey.github.io/papers/automata/}
}
```
