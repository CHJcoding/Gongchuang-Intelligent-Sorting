#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON_BIN:-python3}" hsv_calib.py --apply "$@"
