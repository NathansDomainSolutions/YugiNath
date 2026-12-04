#!/usr/bin/env bash
# Run the YugiNath bot for Dueling Nexus, learning from every game it plays.
#
#   scripts/nexus_bot.sh            # bot server on port 3001 + learner
#   PORT=3002 scripts/nexus_bot.sh
#
# The bot's Dueling Nexus tab needs nexus/yuginath-nexus.user.js (see README,
# "Play it on Dueling Nexus"). After every 3 finished games the learner trains on
# them and keeps the new model only if it beats the old one; the server then plays
# the next duel with it. Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-3001}
PY=external/venv/bin/python
if curl -fs "http://127.0.0.1:$PORT/" >/dev/null 2>&1; then
  echo "Something is already on port $PORT (an old play_neos.sh?). Stop it, or use PORT=3002." >&2
  exit 1
fi
mkdir -p runs/nexus
python3 -m yuginath --config config/blitz.toml nexus serve --port "$PORT" > runs/nexus/server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
until curl -fs "http://127.0.0.1:$PORT/" >/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "the bot server didn't start; see runs/nexus/server.log" >&2; exit 1; }
  sleep 1
done
echo "Bot server: http://127.0.0.1:$PORT (log: runs/nexus/server.log)"
echo "Learning after every 3 games. Ctrl+C stops everything."
python3 -m yuginath --config config/blitz.toml nexus learn --watch --min-games 3
