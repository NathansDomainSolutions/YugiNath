#!/bin/sh
# Keep the Sky Striker grind going: restart it if it ever exits.
# Look-ahead (2026-12-03): 2 CPU teacher workers per round, distilled into the PPO candidate (yuginath/distill.py).
# CUDA graphs off: a stream-capture error (2026-12-03) hung cleanba mid-round.
# Watchdog: if the log is silent for 10 min, the trainer has hung -> kill the grind, loop restarts it.
cd /home/carrie/Projects/YugiNath
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
while true; do
  external/venv/bin/python -m yuginath --config config/striker.toml grind --lp-shaping 0.4 --shaping-rounds 80 --search-workers 2 --distill-lr 1e-4 >> runs/striker-grind.log 2>&1 &
  g=$!
  while kill -0 $g 2>/dev/null; do
    sleep 60
    if [ $(( $(date +%s) - $(stat -c %Y runs/striker-grind.log) )) -gt 600 ]; then
      echo "[watchdog] log silent 10 min at $(date); killing hung grind" >> runs/striker-grind.log
      for c in $(pgrep -P $g); do kill -9 $c; done; kill -9 $g
    fi
  done
  wait $g
  echo "[overnight] grind exited $? at $(date); restarting in 30 s" >> runs/striker-grind.log
  sleep 30
done
