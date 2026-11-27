#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -m py_compile *.py
"$PYTHON_BIN" calib_intrinsic.py --selftest
"$PYTHON_BIN" calib_stereo.py --selftest
"$PYTHON_BIN" color_backend.py --selftest
"$PYTHON_BIN" pc_sort.py --selftest
