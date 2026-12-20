# Timed Automata

![Framework: executions become timed automata, two automata are compared with the similarity metrics M1-M8, and the similarity to one successful reference decides task completion](assets/figures/framework_overview.png)

**A Common Language for Robot Task Comparison: Similarity Metrics Built on Timed Automata**

Aditya Narendra\*, Grik Tadevosyan\*, Hugo Tadashi Kussaba, Matteo Saveriano, Fares J. Abu-Dakka, Abdalla Swikir (\*equal contribution)

[Paper](docs/paper.pdf) · [Project page](https://ozzey.github.io/papers/automata/) · [In-browser calculator](https://ozzey.github.io/papers/automata/#try) · [Results](#paper-results) · [Docs](#docs)

Checking a rollout against a demonstration, a simulator against the real robot,
or one controller against another means comparing two task executions. Timed
automata give that comparison a common language. Each execution becomes a
one-clock timed automaton built from its multimodal signals: locations are the
observed task phases, edges are detected events, a clock carries the phase
durations, and locations store physical features. Two automata are compared
with seven bounded similarity metrics on one scale for every task, and the
similarity to one successful reference verifies task completion. Every score is
a deterministic computation on the recorded signals that takes milliseconds and
needs no video, model query, or learned detector.

## Method

| Metric | Compares |
|---|---|
| M1 | State correspondence: order-preserving alignment of the phase sequences; the completion check |
| M2 | Symbolic labels over the normalized task time |
| M3 | Timing: clock bands of matched phases |
| M4 | Physical features of matched phases, against fixed tolerances |
| M5 | Transitions and guards: event types and measured signatures |
| M6 | Structure: edit distance of the phase sequences |
| M7 | Composite of the above with weights fixed in advance (graded score) |
| M8 | Optional: the composite with weights learned from labeled executions |

Each distance d_k lies in [0, 1] and gives the similarity S_k = exp(−d_k); the
verdict of metric k is S_k ≥ τ_k with one fixed threshold per metric.

## Paper results

131 references, one per scenario, verify 469 real and 2,200 simulated
executions from two robots and five simulators (Isaac Sim, Isaac Lab, MuJoCo,
Gym-PyBullet-Drones and PyFlyt, Unity), covering manipulators and mobile,
legged, aerial, and underwater robots.

### Held-out accuracy

Mean per-task accuracy at the fixed thresholds on the 1,705 held-out executions
of the 43 three-scenario tasks; the thresholds were chosen on scenario 1.

| Metric | τ | Development (scenario 1) | Held out (scenarios 2–3) |
| --- | ---: | ---: | ---: |
| M1 / M6 structural (completion check) | 0.90 | 1.00 | **>0.99** |
| M2 symbolic label | 0.80 | 0.97 | 0.95 |
| M3 timing | 0.70 | 0.93 | 0.93 |
| M4 physical feature | 0.70 | >0.99 | 0.99 |
| M5 transition and guard | 0.70 | >0.99 | 0.99 |
| M7 composite | 0.80 | >0.99 | 0.99 |
| M8 composite, learned weights | 0.70 | – | 0.98 |

Source: paper Section 6.4. >0.99 rounds to 1.00 but is not exact.

![Accuracy of every metric at every threshold on each platform](assets/figures/accuracy_thresholds.png)

*Paper Fig. 7: accuracy of every metric (rows) at every threshold (columns) on
each platform; the fixed threshold of each metric is outlined.*

### Against signal baselines

One threshold per method, shared by all tasks and chosen on scenario 1; mean
per-task accuracy on the held-out executions of the 6 real and 37 simulated
three-scenario tasks.

| Method | AUROC real | AUROC sim | Accuracy real | Accuracy sim |
| --- | ---: | ---: | ---: | ---: |
| Duration ratio | 0.99 | 0.95 | 0.97 | 0.89 |
| DTW (all signals) | 0.97 | 0.98 | 0.88 | 0.79 |
| Euclidean (all signals) | 0.97 | 0.98 | 0.92 | 0.81 |
| HMM distance | 0.94 | 0.90 | 0.87 | 0.87 |
| Timed-automaton conformance (ANODA) | 0.93 | 0.85 | 0.80 | 0.74 |
| PCA + SVM (supervised) | 0.50 | 0.80 | 0.63 | 0.71 |
| **M7 composite (ours)** | **1.00** | **1.00** | **0.98** | **0.99** |

Source: paper Table 4.

### Against a vision-language judge

Claude Opus 5.5 on 16 frames of each of the 319 executions of scenario 2 of 16
simulated tasks.

| Method | Balanced accuracy | Successes accepted | Failures detected |
| --- | ---: | ---: | ---: |
| Judge, zero-shot | 0.86 | 0.96 | 0.77 |
| Judge, with the reference video | 0.92 | 0.98 | 0.86 |
| **M7 composite (ours), logged signals** | **0.99** | **0.98** | **1.00** |

Source: paper Table 6.

### Comparing tasks on one scale

| Same task across platforms, embodiments, controllers | Different tasks |
| --- | --- |
| ![Similarity between references of the same task on two platforms, with two embodiments, and under two controllers](assets/figures/cross_platform.png) | ![First two principal components of the similarity profile of every task reference](assets/figures/task_pca.png) |

*Paper Figs. 8 and 9.* Between simulators the phase structure is largely shared
and the difference lies in timing and physics; a reference recorded on another
platform is not interchangeable. Across the 45 task references the mean
composite similarity between different tasks is 0.45.

## Quick start

```bash
./setup_venv.sh && source .venv/bin/activate
scripts/run_reproduction.sh dataset_sample out/
```

## Docs

- [docs/USAGE.md](docs/USAGE.md): install, the Python API, the pipeline, configuration, repository layout
- [docs/REPRODUCTION.md](docs/REPRODUCTION.md): reproducing the paper, every script, the vision-language judge, the results folder
- [docs/DATA.md](docs/DATA.md): data format, the bundled sample, the full dataset
- [docs/paper.pdf](docs/paper.pdf): the preprint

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

## License

Code: MIT ([LICENSE](LICENSE)). Data: CC BY 4.0.
