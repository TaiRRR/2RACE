#!/usr/bin/env bash
set -euo pipefail
RACE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$RACE_DIR"
RACE_COMMAND="${1:-monitor}"
shift || true
RACE_DEFAULT_PY="${BASELINE_ROOT:-$HOME/release_assets/RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2}/.venvs/obs/bin/python"
RACE_PY=""
RACE_HELP=0
for RACE_ARGUMENT in "$@"; do
    if [[ "$RACE_ARGUMENT" == --help || "$RACE_ARGUMENT" == -h ]]; then
        RACE_HELP=1
    fi
done
race_python_error() {
    mkdir -p "$RACE_DIR/reports"
    RACE_REPORT="$RACE_DIR/reports/RIAL_PYTHON_NOT_FOUND_$(date -u +%Y%m%d_%H%M%S).txt"
    {
        printf '找不到可运行本次 RIAL 实验的 Python。\n'
        printf '原因：%s\n' "$1"
        printf '程序目录：%s\n' "$RACE_DIR"
        printf '默认解释器：%s\n' "$RACE_DEFAULT_PY"
        printf 'RIAL_PYTHON：%s\n' "${RIAL_PYTHON:-未指定}"
        printf 'OBS_PYTHON（兼容旧实验环境）：%s\n' "${OBS_PYTHON:-未指定}"
        printf '请指定已有实验环境，例如：\nexport RIAL_PYTHON="/实际路径/bin/python"\nbash START.sh\n'
        printf '本脚本没有安装或修改任何 Python 环境。\n'
    } > "$RACE_REPORT"
    cat "$RACE_REPORT" >&2
    printf '诊断文件：%s\n' "$RACE_REPORT" >&2
    exit 2
}
if [[ -n "${RIAL_PYTHON:-}" ]]; then
    if [[ -x "$RIAL_PYTHON" ]]; then
        RACE_PY="$RIAL_PYTHON"
    else
        race_python_error 'RIAL_PYTHON 指向的解释器不存在或不可执行。'
    fi
elif [[ -n "${OBS_PYTHON:-}" ]]; then
    if [[ -x "$OBS_PYTHON" ]]; then
        RACE_PY="$OBS_PYTHON"
    else
        race_python_error 'OBS_PYTHON 指向的解释器不存在或不可执行。'
    fi
elif [[ -x "$RACE_DEFAULT_PY" ]]; then
    RACE_PY="$RACE_DEFAULT_PY"
else
    for RACE_CANDIDATE in python3 python; do
        if ! command -v "$RACE_CANDIDATE" >/dev/null 2>&1; then
            continue
        fi
        if [[ "$RACE_HELP" == 1 || ( "$RACE_COMMAND" != start && "$RACE_COMMAND" != resume ) ]]; then
            RACE_PY="$(command -v "$RACE_CANDIDATE")"
            break
        fi
        if "$RACE_CANDIDATE" -c 'import numpy, torch, gymnasium, pettingzoo, pygame' >/dev/null 2>&1; then
            RACE_PY="$(command -v "$RACE_CANDIDATE")"
            break
        fi
    done
fi
if [[ -z "$RACE_PY" ]]; then
    race_python_error '默认环境未找到，当前可用 Python 也没有完整的实验运行依赖。'
fi
if ! RACE_INTERPRETER_ERROR="$("$RACE_PY" -c 'import sys; assert sys.version_info >= (3, 8), "Python 3.8 or newer is required"' 2>&1)"; then
    race_python_error "已选解释器无法启动：$RACE_PY；$RACE_INTERPRETER_ERROR"
fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
exec "$RACE_PY" -B "$RACE_DIR/control.py" "$RACE_COMMAND" "$@"
