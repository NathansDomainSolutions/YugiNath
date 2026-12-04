#!/usr/bin/env bash
# One click: train the bot until you close this window, then save and upload.
# Training runs `grind` (keeps only rounds that beat the best model). When the
# window closes (or Ctrl+C), the best model is uploaded to the GitHub release
# "toon-models" and the training log is committed and pushed.
set -uo pipefail
cd "$(dirname "$0")/.."
G="git -c user.name=NathansDomainSolutions -c user.email=184714143+NathansDomainSolutions@users.noreply.github.com"

finish() {
  trap - EXIT INT TERM HUP
  echo; echo "== Saving and uploading =="
  kill "${TRAIN:-0}" 2>/dev/null; wait "${TRAIN:-0}" 2>/dev/null
  best=$(python3 -c 'import json;print(json.load(open("runs/toon/grind.json"))["best"])' 2>/dev/null)
  if [ -n "$best" ] && [ -f "$best" ]; then
    gh release view toon-models >/dev/null 2>&1 || gh release create toon-models --title "Toon models" --notes "Best Toon model after each training session, named by sha256."
    gh release upload toon-models "$best" --clobber && echo "uploaded $(basename "$best")"
    mkdir -p results/toon && cp runs/toon/grind.csv results/toon/ 2>/dev/null
    cp runs/toon/lineage.jsonl results/toon/ 2>/dev/null
    echo "$(basename "$best")" > results/toon/best.txt
    $G add results/toon decks && $G commit -qm "Training session $(date +%F\ %H:%M): best $(basename "$best" | cut -c1-12)" && git push -q && echo "pushed"
  fi
  sleep 3
}
trap finish EXIT INT TERM HUP
echo "Training the bot. Close this window (or Ctrl+C) to stop, save and upload."
python3 -m yuginath --config config/toon.toml grind &
TRAIN=$!
wait $TRAIN
