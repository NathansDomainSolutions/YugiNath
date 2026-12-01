#!/usr/bin/env bash
# Install ygo-agent (duel engine + PPO trainer) into external/, with its own venv.
#
# Needs: Linux (Ubuntu 22.04+, WSL2, Arch...), git, curl, wget, make, cmake,
# xmake, a C++ compiler no newer than GCC 14, and Python 3.10, 3.11 or 3.12.
# Pick the Python with
#   PYTHON=python3.11 scripts/setup_ygo_agent.sh
# Add CUDA=1 to install the GPU build of JAX (NVIDIA GPU + CUDA 12 driver).
#
# The engine (ygopro_ygoenv) is built from source by default. ygo-agent's prebuilt
# v0.1 binaries are older than the pinned commit and crash with
# "[msg_to_id] cannot find id: 0" as soon as a card asks to declare a card name
# (Crossout Designator, for example). ENGINE=prebuilt downloads them anyway.
#
# The version pins were tested together on Arch Linux with Python 3.12 and an
# RTX 4070 (CUDA=1), 2026-11-27.
set -euo pipefail

YGO_AGENT_COMMIT=dbf5142d49aab2e6beb4150788d4fffec39ae3e5   # main as of 2024-08-16
PYTHON=${PYTHON:-python3.12}

cd "$(dirname "$0")/.."
mkdir -p external

if [ ! -d external/venv ]; then
  "$PYTHON" -m venv external/venv
fi
# shellcheck disable=SC1091
source external/venv/bin/activate
python -m pip install -U pip wheel

if [ "${CUDA:-0}" = "1" ]; then
  pip install "jax[cuda12]<=0.4.28" "jaxlib<=0.4.28"
else
  pip install "jax<=0.4.28" "jaxlib<=0.4.28"
fi
pip install "numpy<2" "flax==0.8.5" "optax==0.2.2" "chex==0.1.86" "distrax==0.1.5" \
  "orbax-checkpoint==0.5.20" "tyro==0.8.5" pandas tensorboardX tqdm

if [ ! -d external/ygo-agent ]; then
  git clone https://github.com/sbl1996/ygo-agent.git external/ygo-agent
fi
cd external/ygo-agent
git fetch --depth 1 origin "$YGO_AGENT_COMMIT" 2>/dev/null || true
git checkout -q "$YGO_AGENT_COMMIT"

# Small fixes to ygo-agent itself. Each one is idempotent.
# - cleanba.py: with --tb-dir None its stand-in writer has no close(), so it
#   crashed after saving the checkpoint.
sed -i 's/^    writer.close()$/    getattr(writer, "close", lambda: None)()/' scripts/cleanba.py
# - Spec(shape, {lo, hi}) is ambiguous for newer compilers; spell out the tuple.
perl -pi -e 's/Spec<(\w+)>\((\{[^{}]*\}), \{/Spec<$1>($2, std::tuple<$1, $1>{/g' \
  ygoenv/ygoenv/core/env_spec.h ygoenv/ygoenv/ygopro/ygopro.h
# - Don't build EDOPro's core: YugiNath doesn't use it, and it fails on GCC 15+.
sed -i 's/"ygopro-core 0.0.2", "edopro-core", /"ygopro-core 0.0.2", /' xmake.lua

# - ygoinf (the AI server) crashed on any card outside the model's card list, so
#   one Drytron card in the opponent's deck ended the bot's game. Treat unknown
#   cards like face-down ones (id 0) instead.
perl -0pi -e 's/    if code not in code_to_id:\n        raise ValueError\(f"Invalid code: \{code\}"\)\n/    if code not in code_to_id:\n        return 0  # unknown card: same as face-down\n/' ygoinf/ygoinf/features.py

# - Newer engine (ygopro-core 2026-11) and its message formats, so 2025-26 cards
#   (the Toon deck) work: see scripts/patches/ygo-agent-core2026.patch.
git checkout -q -- xmake.lua repo ygoenv
git apply "$OLDPWD/scripts/patches/ygo-agent-core2026.patch"
git apply "$OLDPWD/scripts/patches/ygo-agent-card-text.patch"  # card-text input (config train.card_text)
git apply "$OLDPWD/scripts/patches/ygo-agent-announce-retry.patch"  # declare the next card when the core refuses one

# Add the optional offline battle flag; keep the installed script on repeat setups.
if ! git apply --reverse --check "$OLDPWD/scripts/patches/ygo-agent-search.patch" 2>/dev/null; then
  git apply "$OLDPWD/scripts/patches/ygo-agent-search.patch"
fi

SO_DIR=ygoenv/ygoenv/ygopro
if [ "${ENGINE:-source}" = "prebuilt" ]; then
  PYTAG=$(python -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')
  if [ ! -f "$SO_DIR/ygopro_ygoenv.so" ]; then
    curl -fL -o "$SO_DIR/ygopro_ygoenv.so" "https://github.com/sbl1996/ygo-agent/releases/download/v0.1/ygopro_ygoenv_${PYTAG}.so"
  fi
else
  # The pinned libraries (glog 0.6, SQLiteCpp 3.2.1, sqlite 3.43) don't compile
  # with GCC 15+. Use g++-14 or older when the default compiler is newer. Some
  # packages build through CMake, which ignores xmake's --cxx, so put the chosen
  # compiler first on PATH too.
  CXX_BIN=${CXX:-g++}
  if [ -z "${CXX:-}" ] && [ "$(g++ -dumpversion | cut -d. -f1)" -ge 15 ]; then
    CXX_BIN=""
    for v in 14 13 12 11; do
      if command -v "g++-$v" >/dev/null; then CXX_BIN="g++-$v"; break; fi
    done
    if [ -z "$CXX_BIN" ]; then
      echo "Your g++ is $(g++ -dumpversion); the engine's libraries need GCC 14 or older." >&2
      echo "Install one (Arch: pacman -S gcc14; Ubuntu: apt install g++-14) and run this again." >&2
      exit 1
    fi
  fi
  CC_BIN=${CC:-${CXX_BIN/g++/gcc}}
  TOOLS="$PWD/../toolchain-bin"
  mkdir -p "$TOOLS"
  for n in gcc cc; do ln -sf "$(command -v "$CC_BIN")" "$TOOLS/$n"; done
  for n in g++ c++; do ln -sf "$(command -v "$CXX_BIN")" "$TOOLS/$n"; done
  echo "== Building the engine with $CXX_BIN =="
  PATH="$TOOLS:$PATH" CC="$TOOLS/gcc" CXX="$TOOLS/g++" \
    xmake f -y -m release --cc="$CC_BIN" --cxx="$CXX_BIN" --ld="$CXX_BIN" --sh="$CXX_BIN"
  PATH="$TOOLS:$PATH" CC="$TOOLS/gcc" CXX="$TOOLS/g++" xmake b -y ygopro_ygoenv
  # Python would prefer the new tagged .so anyway; drop any old prebuilt one.
  rm -f "$SO_DIR/ygopro_ygoenv.so"
fi

# Downloads the card database (mycard/ygopro-database) and card scripts
# (mycard/ygopro-scripts), then pip-installs ygoenv and ygoai. ygo-agent's
# plain `make` also installs ygoinf (its HTTP inference server), which needs
# tflite-runtime: that has no wheels for Python 3.12, and YugiNath doesn't use it.
make assets script
# Latest card scripts and database (the Makefile pins 2024 ones).
(cd ../ygopro-scripts && git fetch -q origin && git checkout -q origin/master)
for L in en-US:en zh-CN:zh; do wget -q "https://github.com/mycard/ygopro-database/raw/master/locales/${L%%:*}/cards.cdb" -O "assets/locale/${L##*:}/cards.cdb"; done
pip install -e ygoenv
pip install -e .

cd scripts
echo "== Checking duels work (random play, 32 games) =="
python -u eval.py --deck ../assets/deck/ --num_episodes 32 --strategy random --num_envs 16

echo
echo "ygo-agent is ready. From the repo root, try:"
echo "  external/venv/bin/python -m yuginath --config config/smoke.toml run"
