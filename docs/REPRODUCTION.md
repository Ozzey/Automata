# Reproducing the paper

## One command

```bash
scripts/run_reproduction.sh <dataset root> <output dir>
scripts/run_reproduction.sh dataset_sample out/        # on the bundled sample
```

It builds the automata and scores the real-robot and simulated platforms
separately, then produces the paper's comparisons, tables and figures. It writes
`<out>/results/{real,sim}/{automata,scores.csv,m8_weights.json,tables,figures}`,
`<out>/results/comparisons/`, `<out>/results/paper/` and
`<out>/results/baselines/`, one log per step in `<out>/steps/`, and a summary in
`<out>/run_reproduction.log`. `scripts/run_all.sh <dataset root> [results dir]`
runs only the build, score, table and figure steps for one dataset.

On the full dataset the same command gives the contents of [`results/`](../results).

## Scripts

| Script | Produces |
|---|---|
| `10_build_automata.py` | one timed automaton per execution (outcome labels are not read) |
| `11_score_executions.py` | d_k and S_k = exp(−d_k), k = 1..8, of every execution against its scenario's reference; M8 by cross-validation over scenarios |
| `12_make_tables.py` | classification tables per platform from `scores.csv` |
| `13_compare_pairs.py` | all metrics for arbitrary automaton pairs (cross-task, cross-controller, cross-simulator) |
| `14_comparisons.py` | comparison study of the scenario references: platforms, embodiments, tasks, controllers (Figs. 8–9) |
| `15_paper_tables.py` | the metric table, the task tables and the controller table |
| `16_failure_example.py` | the failed execution against its reference (Fig. 3) |
| `17_paper_figures.py` | classification per platform group, accuracy at every threshold (Fig. 7), score spreads, per-case plots |
| `18_automaton_example.py` | from signals to a timed automaton (Fig. 2) |
| `19_comparison_example.py` | how two automata are compared (Fig. 4) |
| `20_make_figures.py` | figures for one dataset from `scores.csv` |
| `21_baselines.py` | the signal baselines against the metrics on the same executions (Table 4) |
| `22_vlm_judge.py` | frames for the vision-language judge, and optional new judge runs |
| `22b_evaluate_judge.py` | scores the archived judge answers and runs the McNemar tests (Table 6) |
| `23_protocol_checks.py` | protocol checks and accuracy at the fixed thresholds per platform group (Table 2) |

Figure and table numbers refer to the [preprint](paper.pdf).

## Vision-language judge

The judgments reported in the paper came from Claude Opus 5.5, one pass per clip
in a fresh context. A model query is not deterministic, so the answers are
archived in `results/vlm/claude_judge/` and scored with
`scripts/22b_evaluate_judge.py`; `scripts/22_vlm_judge.py` extracts the frames
and can query a model for a new run.

## Results folder

| Folder | Contents |
|---|---|
| `results/real/`, `results/sim/` | per-execution scores, M8 weights, tables and figures per group |
| `results/paper/` | classification per platform group, accuracy / precision / F1 at every threshold, spreads, per-case plots |
| `results/comparisons/` | reference similarities, platform, embodiment and controller pairs, task clusters, example figures |
| `results/baselines/` | baseline scores, per-task and summary tables |
| `results/vlm/` | archived judge answers and their evaluation |
| `results/protocol/` | protocol checks and failure modes |
