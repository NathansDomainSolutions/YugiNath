#!/usr/bin/env bash
# Build the synchronous search handle alongside the training installation.
set -euo pipefail
cd "$(dirname "$0")/.."
source external/venv/bin/activate
export PATH="$PWD/external/toolchain-bin:$PATH"
position_patch="$PWD/scripts/patches/ygo-agent-position.patch"
if ! git -C external/ygo-agent apply --reverse --check "$position_patch" 2>/dev/null; then
    git -C external/ygo-agent apply "$position_patch"
fi
mkdir -p external/replay
cp scripts/replay/xmake.lua external/replay/
cd external/replay
xmake f -y -m release --cc=gcc --cxx=g++ --ld=g++ --sh=g++
xmake b -y _ygoreplay
