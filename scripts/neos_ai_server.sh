#!/usr/bin/env bash
# Serve a YugiNath checkpoint over ygo-agent's AI API (ygoinf), the API that
# Neos builds from before May 2026 call when "AI assist" is on in a room.
#
#   scripts/neos_ai_server.sh                      # the latest community model
#   scripts/neos_ai_server.sh path/to.flax_model   # any checkpoint
#
# Listens on http://127.0.0.1:${PORT:-3001}. Runs on the CPU; one game needs little.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=external/venv/bin/python
CKPT=${1:-$($PY -m yuginath community latest)}
PORT=${PORT:-3001}
mkdir -p runs/play
# ygoinf wants one card code per line; pools/code_list.txt also has a script flag.
# Same order, so card ids match what the model was trained with.
cut -d' ' -f1 pools/code_list.txt > runs/play/codes_only.txt
$PY -c 'import ygoinf' 2>/dev/null || $PY -m pip install -q fastapi uvicorn pydantic-settings -e external/ygo-agent/ygoinf
CKPT=$(realpath "$CKPT")
echo "Serving $CKPT on http://127.0.0.1:$PORT (Ctrl+C to stop)"
cd external/ygo-agent/scripts
CHECKPOINT="$CKPT" CODE_LIST="$OLDPWD/runs/play/codes_only.txt" JAX_PLATFORMS=${JAX_PLATFORMS:-cpu} \
  exec ../../venv/bin/uvicorn ygoinf.server:app --host 127.0.0.1 --port "$PORT"
