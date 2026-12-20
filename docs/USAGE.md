# Usage

Commands are relative to the repository root.

## Install

Python ≥ 3.10. Dependencies: numpy, pandas, pyarrow, scipy, pyyaml, matplotlib.

```bash
./setup_venv.sh            # creates .venv and installs the package with test extras
source .venv/bin/activate
pytest
```

The baselines of the paper's comparison (`scripts/21_baselines.py`: duration
ratio, DTW and Euclidean distances, HMM distance, ANODA conformance, PCA + SVM)
need the optional `baselines` extra (hmmlearn, scikit-learn, numba); the core
package does not:

```bash
pip install -e ".[baselines]"
```

## From Python

```python
from automata_metrics import AutomatonFactory, AutomataDistance, Dataset, load_config

config = load_config()
factory = AutomatonFactory(config)
data = Dataset("dataset_sample")
ref, query = data.executions(trial=4)[0], data.executions(trial=1)[0]
result = AutomataDistance(config).compare(factory.build_execution(ref), factory.build_execution(query))
print(result.metric_scores)          # {'M1': ..., ..., 'M7': ...}
```

## Pipeline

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
assets/figures/        figures shown in the README
docs/                  documentation and the paper
```
