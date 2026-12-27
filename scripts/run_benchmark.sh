#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${SPATIALBENCH_PYTHON:-$PWD/.venv/bin/python}"
[[ -x "$PY" ]] || PY=python3
exec "$PY" -m spatialbench run "$@"

