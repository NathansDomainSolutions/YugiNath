#!/usr/bin/env bash
# Build the synchronous search handle alongside the training installation.
set -euo pipefail
cd "$(dirname "$0")/.."
source external/venv/bin/activate
export PATH="$PWD/external/toolchain-bin:$PATH"
mkdir -p external/replay
cp scripts/replay/xmake.lua external/replay/
cd external/replay
xmake f -y -m release --cc=gcc --cxx=g++ --ld=g++ --sh=g++
xmake b -y _ygoreplay
