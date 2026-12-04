#!/usr/bin/env bash
# Play the bot in a private room through Neos, a YGOPro web client.
#
#   scripts/play_neos.sh                      # against the latest community model
#   scripts/play_neos.sh path/to.flax_model   # against any checkpoint
#
# Neos dropped its "AI assist" feature (which hands moves to an AI server) in May
# 2026, so this builds the last version that had it (neos-ts 02c8b4b8) into
# external/neos-ts the first time, and serves it on http://localhost:4173. The bot
# itself runs in scripts/neos_ai_server.sh on port 3001. Needs node and npm.
# Room steps: README, "Play it in a private room".
set -euo pipefail
cd "$(dirname "$0")/.."
NEOS_COMMIT=02c8b4b8f6a07cb4029587925b5dee631ac84e51   # parent of "chore: remove ygo agent feature"
AI_PORT=${AI_PORT:-3001}
WEB_PORT=${WEB_PORT:-4173}
NEOS=external/neos-ts

if [ ! -f "$NEOS/dist/index.html" ]; then
  echo "== Building Neos $NEOS_COMMIT (once) =="
  [ -d "$NEOS" ] || git clone https://github.com/DarkNeos/neos-ts.git "$NEOS"
  git -C "$NEOS" checkout -q "$NEOS_COMMIT"
  git -C "$NEOS" submodule update --init
  # Ask our server by default instead of Moecube's retired one.
  sed -i "s#\"agentServer\": \"[^\"]*\"#\"agentServer\": \"http://127.0.0.1:$AI_PORT\"#" \
    "$NEOS/neos.config.json" "$NEOS/neos.config.prod.json"
  (cd "$NEOS" && npm ci --no-audit --no-fund && npx vite build && cp -r neos-assets dist/)
fi

PASS="NOCHECK#$(shuf -i 100000000-999999999 -n 1)"
scripts/neos_ai_server.sh "$@" &
AI=$!
trap 'kill $AI 2>/dev/null' EXIT
until curl -fs "http://127.0.0.1:$AI_PORT/" >/dev/null; do
  kill -0 $AI 2>/dev/null || { echo "the AI server didn't start" >&2; exit 1; }
  sleep 1
done
cat <<EOF

The bot is ready. Open http://localhost:$WEB_PORT in TWO browser windows.
Log in with YOUR OWN MyCard account (free: click Sign Up on the login page). The
bot has no account of its own: it plays through whichever window has AI Assist
on. Both windows share your login, so you only sign in once.

  Bot window:  click "Custom Room" (自定义房间), turn on
               "Enable AI Assist", room password  $PASS
               pick a deck (Blue-Eyes plays best), click "Duel Ready".
  Your window: same site, "Custom Room", AI assist OFF, same password,
               pick your deck, "Duel Ready". Back in the bot window, "Start Game".

Keep the bot window visible (put your window beside it, not over it): browsers
pause hidden tabs. Ctrl+C here stops everything.

EOF
cd "$NEOS" && npx vite preview --host 127.0.0.1 --port "$WEB_PORT" --strictPort
