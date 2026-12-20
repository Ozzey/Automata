#!/usr/bin/env bash
# Reproduce every result from the dataset, real-robot and simulated platforms
# separately: build, score, tables, figures; then the paper's comparisons, tables and figures.
# Usage: scripts/run_reproduction.sh <dataset root> <output dir>
# Writes <out>/results/{real,sim}/{automata,scores.csv,m8_weights.json,tables,figures},
# <out>/results/comparisons/, <out>/results/paper/ and <out>/results/baselines/
# and one log per step in <out>/steps/; <out>/run_reproduction.log is the summary.
set -euo pipefail
DATASET="${1:?usage: scripts/run_reproduction.sh <dataset root> <output dir>}"
OUT="${2:?usage: scripts/run_reproduction.sh <dataset root> <output dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
mkdir -p "$OUT/steps"
SUMMARY="$OUT/run_reproduction.log"
: > "$SUMMARY"

run() {  # run <step name> <command...>: log to steps/<name>.log, time it in the summary
    local name="$1"; shift
    local start=$SECONDS
    echo "$ $*" > "$OUT/steps/$name.log"
    if "$@" >> "$OUT/steps/$name.log" 2>&1; then
        echo "ok   $name ($((SECONDS - start)) s): $(tail -n 1 "$OUT/steps/$name.log")" | tee -a "$SUMMARY"
    else
        echo "FAIL $name ($((SECONDS - start)) s), see steps/$name.log" | tee -a "$SUMMARY"
        exit 1
    fi
}

echo "dataset: $DATASET" >> "$SUMMARY"
"$PY" -c "import platform, numpy, pandas, pyarrow, scipy; print('python', platform.python_version(), '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__, '| scipy', scipy.__version__)" >> "$SUMMARY"
PLATFORMS=$("$PY" -c "import sys, pandas as pd; print(' '.join(sorted(pd.read_parquet(sys.argv[1]).platform.unique())))" "$DATASET/metadata.parquet")

for GROUP in real sim; do
    R="$OUT/results/$GROUP"
    mkdir -p "$R/per_platform"
    for P in $PLATFORMS; do
        if [[ "$GROUP" == real && "$P" != real ]] || [[ "$GROUP" == sim && "$P" == real ]]; then continue; fi
        run "${GROUP}_10_build_${P}" "$PY" "$HERE/10_build_automata.py" --dataset "$DATASET" --platform "$P" --out "$R/automata"
        run "${GROUP}_11_score_${P}" "$PY" "$HERE/11_score_executions.py" --dataset "$DATASET" --platform "$P" \
            --automata "$R/automata" --out "$R/per_platform/$P/scores.csv"
    done
    # M8 is fit per platform, so the per-platform score files concatenate without change.
    run "${GROUP}_merge" "$PY" -c "
import json, sys, pathlib, pandas as pd
r = pathlib.Path(sys.argv[1]); parts = sorted(r.glob('per_platform/*/scores.csv'))
pd.concat([pd.read_csv(p, dtype={'scenario': str}) for p in parts], ignore_index=True).to_csv(r / 'scores.csv', index=False, float_format='%.6f')
fits = [f for p in parts for f in json.loads((p.parent / 'm8_weights.json').read_text())]
(r / 'm8_weights.json').write_text(json.dumps(fits, indent=2))
print(f'merged {len(parts)} platforms into {r / \"scores.csv\"}')" "$R"
    run "${GROUP}_12_tables" "$PY" "$HERE/12_make_tables.py" --scores "$R/scores.csv" --out "$R/tables"
    run "${GROUP}_20_figures" "$PY" "$HERE/20_make_figures.py" --scores "$R/scores.csv" --tables "$R/tables" --out "$R/figures"
done
# Paper: comparisons between references, tables, the failure example, and figures per platform group.
run "paper_14_comparisons" "$PY" "$HERE/14_comparisons.py" --dataset "$DATASET" --results "$OUT/results"
run "paper_15_tables" "$PY" "$HERE/15_paper_tables.py" --dataset "$DATASET" --results "$OUT/results" --out "$OUT/results/comparisons"
run "paper_16_failure_example" "$PY" "$HERE/16_failure_example.py" --dataset "$DATASET" --results "$OUT/results"
run "paper_17_figures" "$PY" "$HERE/17_paper_figures.py" --results "$OUT/results"
run "paper_18_automaton_example" "$PY" "$HERE/18_automaton_example.py" --dataset "$DATASET" --results "$OUT/results"
run "paper_19_comparison_example" "$PY" "$HERE/19_comparison_example.py" --dataset "$DATASET" --results "$OUT/results"
# Baselines (needs the `baselines` extra): writes <out>/results/baselines/.
run "paper_21_baselines" "$PY" "$HERE/21_baselines.py" --dataset "$DATASET" --results "$OUT/results" --jobs "${BASELINE_JOBS:-4}"
run "paper_23_protocol_checks" "$PY" "$HERE/23_protocol_checks.py" --dataset "$DATASET" --results "$OUT/results"
echo "results in $OUT/results" | tee -a "$SUMMARY"
