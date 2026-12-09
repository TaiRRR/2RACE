#!/usr/bin/env bash
set -euo pipefail
MMR_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec python3 -B "$MMR_ROOT/control.py" diagnose "$@"
