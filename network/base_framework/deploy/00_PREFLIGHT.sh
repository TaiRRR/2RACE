#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT:$ROOT/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON="${TMC_BOOTSTRAP_PYTHON:-python3}"
if [[ -x "$ROOT/.venvs/edge/bin/python" ]]; then PYTHON="$ROOT/.venvs/edge/bin/python"; fi
exec "$PYTHON" -m launcher.cli preflight "$@"
