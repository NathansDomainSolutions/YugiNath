#!/bin/sh
# Usage: collect.sh CHECKPOINT OUTDIR WORKERS GAMES SEED [BUDGET]
# Self-play games with look-ahead on every idle/battle/chain decision; each worker gets 2 CPU threads
# from the top of the machine (15,14 / 13,12 / ...) and writes one npz of teacher targets per game.
R=/home/carrie/Projects/YugiNath
M=$1; out=$2; n=$3; games=$4; seed=$5; budget=${6:-1.0}
mkdir -p $out
cd $R/external/ygo-agent/scripts
i=0
while [ $i -lt $n ]; do
  a=$((15-2*i)); b=$((14-2*i))
  setsid taskset -c $b,$a env JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false YGO_CARD_TEXT=$R/pools/card_text_tcg.npy \
    $R/external/venv/bin/python -u $R/scripts/battle.py --search --search-next-turn --search-chains --search-budget $budget \
    --search-targets $out/w$i --deck $R/decks/skystriker.ydk --code-list-file $R/pools/code_list_tcg.txt \
    --num-embeddings 16384 --checkpoint1 $M --checkpoint2 $M --num-episodes $games --num-envs $games --env-threads 1 \
    --seed $((seed+1000*i)) --verbose > $out/w$i.log 2>&1 < /dev/null &
  echo $! >> $out/pids
  i=$((i+1))
done
