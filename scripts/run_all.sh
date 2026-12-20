#!/usr/bin/env bash
# Reproduce every result for one dataset: build, score, tables, figures.
# Usage: scripts/run_all.sh <dataset root> [results dir]
set -euo pipefail
DATASET="${1:?usage: scripts/run_all.sh <dataset root> [results dir]}"
RESULTS="${2:-results}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"

"$PY" "$HERE/10_build_automata.py"   --dataset "$DATASET" --out "$RESULTS/automata"
"$PY" "$HERE/11_score_executions.py" --dataset "$DATASET" --automata "$RESULTS/automata" --out "$RESULTS/scores.csv"
"$PY" "$HERE/12_make_tables.py"      --scores "$RESULTS/scores.csv" --out "$RESULTS/tables"
"$PY" "$HERE/20_make_figures.py"     --scores "$RESULTS/scores.csv" --tables "$RESULTS/tables" --out "$RESULTS/figures"
echo "results in $RESULTS"
