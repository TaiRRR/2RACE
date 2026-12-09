#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT:$ROOT/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON="${TMC_BOOTSTRAP_PYTHON:-python3}"
if [[ -x "$ROOT/.venvs/edge/bin/python" ]]; then PYTHON="$ROOT/.venvs/edge/bin/python"; fi
fetch_status=0
prepare_status=0
"$PYTHON" -m launcher.cli import-resources "$@" || fetch_status=$?
"$PYTHON" tools/prepare_server_resources.py || prepare_status=$?
if (( fetch_status != 0 || prepare_status != 0 )); then
  printf 'Resource import exit=%s; independent preparation exit=%s. Original errors retained in acquisition/preparation receipts.\n' "$fetch_status" "$prepare_status" >&2
  if (( fetch_status != 0 )); then exit "$fetch_status"; fi
  exit "$prepare_status"
fi
