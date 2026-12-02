#!/bin/sh
# usage: launch.sh NAME SEEDBASE [ENV=VAL ...]  -> 6 pinned shards x 43 games, optional per-half variants via NAME2
R=/home/carrie/Projects/YugiNath
M=${MODEL:-$R/runs/community/models/6b0a1feb7d411356a7abf9500fd942224a5ba4163482e57deb7c3cba70ee502b.flax_model}
name=$1; first=$2; count=$3; seed=$4; shift 4
cd $R/external/ygo-agent/scripts
i=$first
while [ $i -lt $((first+count)) ]; do
  c=$((4+i))
  setsid taskset -c $c env "$@" JAX_PLATFORMS=${JAXP:-cpu} XLA_PYTHON_CLIENT_PREALLOCATE=false YGO_CARD_TEXT=$R/pools/card_text_tcg.npy \
    $R/external/venv/bin/python -u $R/scripts/battle.py --search --search-nopeek --deck $R/decks/skystriker.ydk \
    --code-list-file $R/pools/code_list_tcg.txt --num-embeddings 16384 --checkpoint1 $M --checkpoint2 $M \
    --num-episodes ${GAMES:-86} --num-envs ${GAMES:-86} --env-threads 1 --seed $((seed+i)) --verbose ${EXTRA:-} \
    > $R/runs/nopeek/$name-$i.log 2>&1 < /dev/null &
  i=$((i+1))
done
