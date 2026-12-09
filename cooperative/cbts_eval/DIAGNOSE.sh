#!/usr/bin/env bash
set -euo pipefail
CBTS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec python3 -B "$CBTS_ROOT/control.py" diagnose "$@"
