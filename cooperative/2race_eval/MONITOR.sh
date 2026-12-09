#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PY="${OBS_PYTHON:-${BASELINE_ROOT:-$HOME/release_assets/RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2}/.venvs/obs/bin/python}"
exec "$PY" -B control.py monitor "$@"
