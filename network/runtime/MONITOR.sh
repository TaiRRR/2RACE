#!/usr/bin/env bash
set -euo pipefail
2RACE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$2RACE_ROOT/scripts/python217.sh" monitor "$@"
