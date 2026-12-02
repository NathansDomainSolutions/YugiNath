#!/bin/sh
# Keep the Sky Striker grind going: restart it if it ever exits.
cd /home/carrie/Projects/YugiNath
while true; do
  external/venv/bin/python -m yuginath --config config/striker.toml grind --lp-shaping 0.4 --shaping-rounds 80 >> runs/striker-grind.log 2>&1
  echo "[overnight] grind exited $? at $(date); restarting in 30 s" >> runs/striker-grind.log
  sleep 30
done
