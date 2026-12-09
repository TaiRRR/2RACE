#!/usr/bin/env bash
set -euo pipefail
CHAIN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$CHAIN_DIR"
exec python3 -B "$CHAIN_DIR/chain.py" diagnose "$@"
