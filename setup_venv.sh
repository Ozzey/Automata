#!/usr/bin/env bash
# Create a CPU-only virtual environment in ./.venv and install the package.
# Usage: ./setup_venv.sh [python-executable]
set -euo pipefail

PY="${1:-python3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${PY}" -m venv "${ROOT}/.venv"
# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e "${ROOT}[dev]"
python -c "import automata_metrics, numpy, pandas, scipy; print('automata_metrics', automata_metrics.__version__)"
echo "Done. Activate with: source .venv/bin/activate"
