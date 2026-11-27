#!/usr/bin/env bash
set -euo pipefail
# Gemini Max 2bc5:0614 requires the legacy SDK v1.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-$HOME/GC_ubuntu_20261127/plan_pc_h7}"
mkdir -p "$TARGET/.deps"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if "$PYTHON_BIN" -c 'import pyorbbecsdk' >/dev/null 2>&1; then
  echo 'Python binding already imports. Checking devices with existing installation.'
  exec "$PYTHON_BIN" "$TARGET/gemini_probe.py"
fi
if ! dpkg-query -W -f='${Status}\n' build-essential cmake python3-dev pybind11-dev libusb-1.0-0-dev 2>/dev/null | awk 'BEGIN {ok=1; n=0} {n++; if ($0 != "install ok installed") ok=0} END {exit !(ok && n==5)}'; then
  sudo apt-get update
  sudo apt-get install -y build-essential cmake python3-dev pybind11-dev curl libusb-1.0-0-dev
fi
SDK="$TARGET/.deps/pyorbbecsdk-1.3.4"
ARCHIVE="$TARGET/.deps/pyorbbecsdk-v1.3.4.tar.gz"
if [ ! -f "$SDK/CMakeLists.txt" ]; then
  if [ -f "$HERE/pyorbbecsdk-v1.3.4.tar.gz" ]; then
    cp "$HERE/pyorbbecsdk-v1.3.4.tar.gz" "$ARCHIVE"
  else
    curl --fail --location --retry 3 'https://codeload.github.com/orbbec/pyorbbecsdk/tar.gz/refs/tags/v1.3.4' -o "$ARCHIVE"
  fi
  tar -xzf "$ARCHIVE" -C "$TARGET/.deps"
fi
cmake -S "$SDK" -B "$SDK/build" -DPython3_EXECUTABLE="$(command -v "$PYTHON_BIN")"
cmake --build "$SDK/build" --parallel 2
cmake --install "$SDK/build"
export PYTHONPATH="$SDK/install/lib${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" -c 'import pyorbbecsdk; print("SDK binding loaded from", pyorbbecsdk.__file__)'
# Source this file in the same terminal before running any existing launcher.
printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$SDK/install/lib" > "$TARGET/gemini_env.sh"
echo "Binding built successfully. USB devices:"
lsusb -d 2bc5: || true
echo "For subsequent commands: source $TARGET/gemini_env.sh"
"$PYTHON_BIN" "$TARGET/gemini_probe.py"
