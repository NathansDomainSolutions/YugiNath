#!/bin/sh
# Live Dueling Nexus server with the search config that passed no-peek testing
# (main+chain, next-turn rollouts, 4 samples, prior 0.2, margin 0.15: 171/302 = 56.6% vs greedy, 2026-12-01).
cd /home/carrie/Projects/YugiNath
exec env YUGINATH_SEARCH_BUDGET=3 YN_SEARCH_MAIN=1 YN_SEARCH_CHAIN=1 YN_SEARCH_NEXT_TURN=1 YN_SEARCH_SAMPLES=4 \
  YN_SEARCH_PROCESSES=4 YN_SEARCH_BATCH=1 YN_SEARCH_PRIOR=0.2 YN_SEARCH_MARGIN=0.15 YN_SEARCH_LOG=1 \
  JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  external/venv/bin/python -m yuginath --config config/striker.toml nexus serve --port 3001
