# YugiNath

A Yu-Gi-Oh! bot that learns by playing itself and rebuilds its own deck.

> [!IMPORTANT]
> **The bot cannot be trained on the same problem twice.** Every training run,
> on anyone's computer, plays games from seeds that have never been used before.
> The [community ledger](community/ledger.jsonl) records every seed ever trained,
> and GitHub automatically rejects a contribution that reuses one. Every run is new
> practice, so the bot keeps getting better instead of replaying games it has
> already seen. [Train it yourself](#train-the-bot-yourself) and your run becomes
> part of the shared model.

This first milestone is the whole loop working end to end, not a strong bot. One
command runs as many rounds as you ask for. Each round does three things:

1. **Train:** the player trains by self-play (PPO with an LSTM, using [ygo-agent]'s
   trainer) on the current champion deck, continuing from its last checkpoint.
2. **Mutate:** it makes 8 variants of the champion by swapping 1 to 3 cards for
   others from a card pool. Every variant has to pass the deck rules and the banlist.
3. **Score:** the variants duel the champion in the real rules engine. The better
   half survives and plays more games until one is left (successive halving). That
   one then plays 400 fresh games against the champion and replaces it only if it
   wins 55% or more.

The starting deck is ygo-agent's tested Blue-Eyes list.

## How the bot plays

The bot doesn't drive a game client. It runs its own copy of the rules engine,
ygopro-core (the engine behind YGOPro), through ygo-agent's `ygoenv`, with no
screen. That's how it can play thousands of duels quickly. To play it yourself,
see [Play it in a private room](#play-it-in-a-private-room) or `play` below.

## Setup

You need Linux (Ubuntu 22.04 or newer, Arch, or WSL2 on Windows), git, curl, wget,
make, cmake, [xmake](https://xmake.io), GCC 14 or older (alongside a newer one is
fine: Arch `gcc14`, Ubuntu `g++-14`) and Python 3.10, 3.11 or 3.12 (`uv python
install 3.12` works if your system Python is newer). A consumer NVIDIA GPU is enough
for training. ygo-agent's author trained on a GTX 1650 laptop.

```bash
git clone https://github.com/nathansdomainsolutions/yuginath.git
cd yuginath
CUDA=1 PYTHON=python3.12 scripts/setup_ygo_agent.sh   # leave out CUDA=1 without a GPU
# PYTHON can be a full path, e.g. PYTHON=$(uv python find 3.12)
```

The setup script:

- makes a virtual environment in `external/venv`
- installs JAX 0.4.28 or older and the libraries ygo-agent's trainer uses
- clones ygo-agent into `external/ygo-agent` at a pinned commit
- applies a few small fixes to it (listed in the script)
- builds its engine, ygopro_ygoenv, from source with xmake. ygo-agent's prebuilt
  binaries are older than the pinned commit and crash on cards that declare a card
  name, such as Crossout Designator. `ENGINE=prebuilt` uses them anyway.
- downloads the card database and card scripts
- plays 32 random duels to check the engine works

If the engine build fails, see the troubleshooting section of ygo-agent's README.
Building with GCC 15 or newer fails inside the pinned libraries; the script picks
`g++-14` (or older) automatically when it's installed.

## Running it

From the repo root:

```bash
# 1. Plumbing test with no engine (coin flips instead of duels). Runs anywhere.
python3 -m yuginath --config config/smoke-fake.toml run

# 2. Tiny real run: real duels on CPU and one PPO update. Takes minutes.
external/venv/bin/python -m yuginath --config config/smoke.toml run

# 3. The real thing: 3 rounds, about 2,000 duels and 50 PPO updates each.
external/venv/bin/python -m yuginath run
external/venv/bin/python -m yuginath run --rounds 10   # more rounds
```

## Train it, then play it

```bash
external/venv/bin/python -m yuginath --config config/blitz.toml train   # about 5 minutes on an RTX 4070
external/venv/bin/python -m yuginath play            # you go first
external/venv/bin/python -m yuginath play --second   # the player goes first
```

`play` is a text duel in the terminal: it lists your options, you type a number
and press Enter, and `quit` stops. Both sides use the champion deck. It shows
only what your seat can see. There's no board view yet, so scroll up to follow
what's on the field. Five minutes of training makes a very weak opponent; run
`train` again to keep going from the last checkpoint.

Running `run` again carries on: the next run starts from the saved champion and the
last checkpoint, with fresh random seeds.

The pieces also work on their own:

```bash
python3 -m yuginath check decks/champion.ydk               # what rules a deck breaks
python3 -m yuginath repair my_deck.ydk my_deck_legal.ydk   # make a deck legal
python3 -m yuginath mutate decks/champion.ydk --n 4        # 4 legal variants in runs/variants/
external/venv/bin/python -m yuginath evaluate decks/champion.ydk runs/variants/*.ydk --games 200
```

`evaluate` plays the first deck against each of the others, half the games going
first, and prints a win-rate table with 95% confidence intervals. Without
`--checkpoint`, both sides play random legal moves.

### Settings

`config/default.toml` holds everything you're likely to change:

- **Banlist:** `rules.banlist_name`. The default is the 2026.10 TCG list; `"2026.10 OCG"` is also included.
- **Card pool:** `pool.file`. See `pools/README.md`.
- **Search size:** `mutation.candidates`, `scoring.halving_start_games`, `scoring.accept_games` and `scoring.accept_threshold`.
- **Training per round:** `train.iterations`, plus the GPU ids.

Defaults for anything not set live in `yuginath/config.py`.

## Play it on Dueling Nexus

The bot can play on [Dueling Nexus](https://duelingnexus.com) from its own account,
in private rooms with you or against Dueling Nexus's built-in bot, and it learns from
every game it plays there.

**How it works:** a userscript runs in the bot account's duel tab. Whenever the duel
asks for a decision, it reads the board from Dueling Nexus's own client, asks the
YugiNath server on your computer for a move, and answers through Dueling Nexus's own
connection. The login never leaves the page. The server records each decision, and when
the game ends the bridge reports who won.

**Set up once:**

1. Make a separate Dueling Nexus account for the bot, and import `decks/champion.ydk`
   into it (My Decks → Import from → YDKE URL, or Upload YDK).
2. Use a separate browser or browser profile for the bot, so the script never plays
   for you. Install [Violentmonkey](https://violentmonkey.github.io/) there, then open
   [`nexus/yuginath-nexus.user.js`](nexus/yuginath-nexus.user.js) (Raw) to install it.
   Log in to the bot's account in that profile.
3. Start the bot server and its learner (port 3001 must be free, so stop any old
   `play_neos.sh` first):

   ```bash
   scripts/nexus_bot.sh
   ```

**Play it:** in the bot's browser, host a game: Duel Zone → Custom game, set
Visibility to **Private game**, Create game. In the duel tab, click the
**YugiNath: OFF** button (bottom right) once to switch it on; that browser remembers
it. Enter the duel, pick the deck, Ready. Send yourself the game's link
(`duelingnexus.com/duel/NA-...`) and join from your own browser. For practice without
you, use Bot duel instead of Custom game: it plays Dueling Nexus's bot, Nyx.

**Live look-ahead.** Run `bash scripts/build_replay.sh` once after setting up
ygo-agent, then install the current userscript and restart the Nexus server.
The bridge sends its prediction payload to `POST /search`. The response's
`action_index` indexes the live prompt, and `search_samples` counts completed
hidden-card samples. The live server defaults to `YUGINATH_SEARCH_BUDGET=0`.
For offline evaluation, use `--search --search-nopeek --search-budget 3`.
`YN_SEARCH_MAIN` and `YN_SEARCH_CHAIN` independently control main/battle
and chain search. The no-peek harness also takes `--search-chains` to test
chains. `YN_SEARCH_NEXT_TURN=1` selects the existing next-turn horizon for
main/battle search. Chain search always uses that horizon.

The engine rebuilds the visible board and the bot's hand, shuffles its
remaining deck, and uses revealed archetype cards to narrow the deck lists in
`runs/meta/decks`. Each worker scores every shortlisted move on the same
hidden-card samples. The policy handles prompts with too few comparable
samples. Chain search covers free response windows on the opponent's main
phase, battle step, and end phase. The bridge tracks open links and the
policy handles prompts when links are active or their state is unknown.
Reconstruction loses once-per-turn flags and lingering effects.

**Learning:** after every 3 finished games, `scripts/nexus_bot.sh` trains on them
with PPO, then plays the result against the old model for 256 games. It keeps the new
model only if it wins at least half, and the next duel uses it. Each game is learned
from once, then marked used, so no game is trained twice. Kept models are written to
`runs/nexus/lineage.jsonl`; `nexus learn --submit` also opens a community pull
request, which the ledger check accepts once no Dueling Nexus game repeats.

```bash
python3 -m yuginath nexus games    # every recorded game, won or lost, learned from or not
```

Things to know:

- Keep it to private rooms and bot duels. Dueling Nexus doesn't offer bots, so in
  matchmaking it would be playing people who don't know. The account could be banned.
- The model knows the 864 cards in `pools/code_list.txt`. It treats any other card it
  sees like a face-down one, so it plays on but understands less.
- Animations are switched off in the bot's tab, so it doesn't freeze when the tab is
  out of sight.
- A few rare prompts the model can't answer yet (announcing a card, some multi-zone
  picks) get a safe default answer. `window.YugiNath.status()` in the tab's console
  shows how often that happens.

## Play it in a private room

You can duel the bot in a private room in [Neos](https://github.com/DarkNeos/neos-ts),
an open-source YGOPro web client, instead of the text duel:

```bash
scripts/play_neos.sh                      # the latest community model
scripts/play_neos.sh path/to.flax_model   # any checkpoint
```

The first run builds Neos into `external/neos-ts` (needs node and npm). After that,
the script starts the bot on port 3001, serves Neos on http://localhost:4173, and prints
a fresh room password like `NOCHECK#123456789`. Then:

1. Open http://localhost:4173 in **two** browser windows and log in with your own
   free [MyCard](https://accounts.moecube.com) account (Sign Up on the login page).
   The bot has no account: it plays through whichever window has AI Assist on, and
   both windows share your login. The language setting is under your
   avatar → System Settings.
2. **Bot window:** Match → Custom Room, turn on **Enable AI Assist**, enter the
   password, pick a deck, Duel Ready.
3. **Your window:** Match → Custom Room, AI assist off, same password, pick a deck,
   Duel Ready. Back in the bot window, Start Game.

The room is on the public Koishi server, but no one else can join without the password.
Keep the bot window visible, beside yours rather than behind it: browsers pause hidden
tabs.

The bot only knows the 864 cards in `pools/code_list.txt`, and that includes the cards
it sees you play. Give it `decks/champion.ydk` (what it trained on), and play one of
ygo-agent's decks yourself (import a `.ydk` from `external/ygo-agent/assets/deck/` in
Neos's deck builder). These are fully covered: BestowedDragon, Blackwing, Branded60,
CenturIon, Chimera, Floowandereeze, Hero, Labrynth, MaxDragon, Pachycephalo, Shaddoll,
Shiranui, SinfulSnake, SnakeEyeAlter, SnakeEyeFire, SnakeEyeTear and Voiceless.

Why a local build: Neos removed AI assist from neos.moecube.com in May 2026
(neos-ts `dcc8cd4`), so the script builds the version just before that (`02c8b4b8`)
and points it at your own bot. For Dueling Nexus, see the section above.

## Train the bot yourself

Anyone with an NVIDIA GPU can make the shared model stronger. After the
[setup](#setup):

```bash
gh auth login        # once: the GitHub CLI uploads your model and opens the pull request
external/venv/bin/python -m yuginath --config config/blitz.toml community contribute --submit
```

That one command:

1. downloads the latest community model (the last line of `community/ledger.jsonl`)
2. picks a **problem nobody has trained before**: a seed whose game seeds overlap
   no earlier run, checked against every line of the ledger
3. trains the model on it (about 5 minutes on an RTX 4070 with `config/blitz.toml`;
   `--iterations 400` trains about 5 times longer)
4. plays 256 games of the new model against the one it started from. If the new
   one wins less than half, training made it worse, and nothing is submitted.
5. uploads the model to a release on your fork and opens a pull request adding one
   line to the ledger

Leave out `--submit` to train and test without sending anything.

Every pull request is checked automatically ([ledger-check](.github/workflows/ledger-check.yml)):

- the ledger is append-only, with one new line per pull request
- the problem's seed and game seeds were never trained before
- training started from the newest model, so the model only moves forward. If
  someone else's run is merged while you train, run `contribute` again: you get a
  new problem, so no work is repeated.
- the new model beat the model it started from
- the uploaded model's sha256 matches the ledger

Once a contribution is merged, [ledger-publish](.github/workflows/ledger-publish.yml)
copies its model into this repo's
[`community-models`](https://github.com/NathansDomainSolutions/YugiNath/releases/tag/community-models)
release, and the next contributor starts from it. Models are flax msgpack files:
plain numbers, with no code that runs when they're loaded.

Other commands:

```bash
python3 -m yuginath community used       # every problem already trained
python3 -m yuginath community check      # validate the ledger, as CI does
external/venv/bin/python -m yuginath community latest   # download the current model
external/venv/bin/python -m yuginath play --checkpoint "$(external/venv/bin/python -m yuginath community latest)"
```

See [community/README.md](community/README.md) for what a ledger line holds.

## Where data lives

| What | Where | In git? |
|---|---|---|
| Code | `yuginath/`, `scripts/`, `tests/` | Yes |
| Current champion deck | `decks/champion.ydk` | Yes |
| Every accepted champion | `decks/history/` | Yes |
| Starting deck, card pool, banlists | `decks/start/`, `pools/`, `banlists/` | Yes |
| Round results | `results/history.csv`, `results/rounds/*.json` | Yes |
| Model checkpoints (`.flax_model`) | `runs/checkpoints/` | No |
| Every duel played (SQLite) | `runs/duels.sqlite` | No |
| Duel jobs, temp decks, loop state | `runs/` | No |
| ygo-agent, the engine, card scripts | `external/` | No |

The loop doesn't commit for you. After a run, commit `decks/` and `results/` to
keep the history.

Checkpoints are large binary files and the duel log grows by about 2,000 rows a
round, so `.gitignore` keeps them out of normal git. To keep a good checkpoint:

- **GitHub releases (simplest):** create a release and attach the `.flax_model`
  file. Each file can be up to 2 GB, and releases don't count against the repo's size.
- **Git LFS:** run `git lfs install`, then `git lfs track "*.flax_model"`, and
  commit `.gitattributes`. Then move the files you want out of `runs/` and commit
  them. GitHub's free LFS storage is limited, so keep only the checkpoints worth keeping.

## Licences

| Piece | Licence | How this repo uses it |
|---|---|---|
| [ygo-agent] (ygoenv, ygoai, trainer) | MIT (some envpool parts Apache-2.0) | Downloaded into `external/` at setup, not copied in. The starting Blue-Eyes list comes from its `assets/deck/`. |
| [ygopro-core, Fluorohydride](https://github.com/Fluorohydride/ygopro-core) | MIT | The engine inside ygo-agent's default `YGOPro-v1` environment |
| [ygopro-scripts, mycard](https://github.com/mycard/ygopro-scripts) | GPL-2.0 | Card scripts the engine runs; downloaded by ygo-agent's `make` |
| [ygopro-core, Project Ignis/EDOPro](https://github.com/edo9300/ygopro-core) and [CardScripts](https://github.com/ProjectIgnis/CardScripts) | AGPL-3.0 | Only used if you switch to ygo-agent's `EDOPro` environment. Not used by default. |
| Banlist data | From the [YGOPro client](https://github.com/Fluorohydride/ygopro)'s `lflist.conf` (GPL-2.0 repo) | Card codes and limits only |

What that means for you:

- The default setup uses MIT-licensed code plus GPL-2.0 card scripts. Nothing GPL
  or AGPL is copied into this repo; it's downloaded at setup.
- **If you share the bot with the card scripts bundled in** (for example, a
  download with everything included), the GPL-2.0 terms apply to that bundle:
  include the source and the licence.
- **If you switch to the EDOPro engine and run the bot as a service other people
  can play against over the internet**, AGPL-3.0 requires you to offer them your
  source code, changes included.
- This repo has no licence file yet. Without one, others can see the code but may
  not reuse it. Pick one when you're ready: MIT for permissive, AGPL-3.0 to match
  EDOPro's copyleft.

Yu-Gi-Oh! card names and the game belong to Konami. This is a fan research
project.

## What's tested and what isn't

- **Tested here:** `python3 -m pytest` runs 39 tests. They cover:
  - deck files, banlist parsing and deck rules, and the card list
  - 500 random mutations, all checked legal
  - successive halving and seat-balanced scoring
  - a full three-round loop on the fake backend
  - the real ygoenv runner, driven by stand-in `ygoenv`/`ygoai` modules (`tests/stubs/`)
  - the `play` output filter
  - the community ledger: seeds match what cleanba.py really plays, reused or overlapping
    seeds are rejected, history can't be edited, and the model only moves forward
  - Dueling Nexus ledger entries: a recorded game can't be learned from twice
- **Run on a real machine** (Arch Linux, Python 3.12, RTX 4070, 2026-11-28):
  setup, `config/smoke.toml`, `config/blitz.toml` training and `play`. Also
  `community contribute --submit` end to end: it trained on a fresh problem, won 66.4%
  of 256 games against the genesis model and opened pull request #2, which passed the
  ledger check. The head-to-head is sane: a model against itself scores 50.8%.
  `scripts/play_neos.sh`: Neos builds and loads, the bot server answers, and the MyCard
  login redirects back to it.
- **Dueling Nexus, run for real (2026-11-29):** the bridge played full duels against
  Nyx from the bot's account, with every decision made by the model and no fallbacks. A
  game was recorded (46 decisions), `nexus learn` trained on it, the replay matched the
  model's own recorded choices (KL 0.0002 before training), and the result was kept at
  50.8% over 128 games. Not run yet: a duel against a person in a private room.
- **Not run yet:** the full `config/default.toml` run (3 rounds of 50 PPO updates
  and about 2,000 duels each), and a full Neos duel against the bot (it needs a MyCard
  account).

Two bugs made real runs before 2026-11-28 meaningless, and both now fail loudly:

- ygo-agent's current card list has more cards than the model has slots for, so
  the model returned NaN and training learned nothing. YugiNath now uses
  `pools/code_list.txt`.
- Duels run by the YugiNath runner (not training) started in the wrong folder,
  where the engine silently loads every card script as empty: no card had effects.

Known gaps for the next steps:

- The duel log has the winner, who went first, game length and the deck in each
  seat. It doesn't have the cards drawn and used yet. ygoenv doesn't report those
  per game, so the per-card stats in the plan need a change on the engine side.
- There's no opening-hand pre-filter yet. Every candidate goes straight to duels.
- The same frozen player pilots both decks in every scoring match, and the deck
  isn't an input to the network yet. A deck can look worse just because the player
  hasn't learned it. That's why each round trains on the champion first.

[ygo-agent]: https://github.com/sbl1996/ygo-agent

### Offline look-ahead

Run `bash scripts/build_replay.sh` after installing ygo-agent. This builds a
separate replay extension using the installed engine source. From the repo
root, run the Sky Striker mirror match with:

```bash
external/venv/bin/python - <<'PY'
import json
from pathlib import Path
from yuginath.community import head_to_head
from yuginath.config import load_config

cfg = load_config("config/striker.toml")
model = "runs/community/models/f336dc7abc8a4d49be67ee8dcddf94773601dae6a5d2c5ba646e0aafdb777464.flax_model"
result = head_to_head(cfg, Path("decks/skystriker.ydk"), model, model, 256, 20261130, search=True)
print(json.dumps(result, indent=2))
PY
```

The evaluator alternates the search seat and reports a 95% Wilson interval,
decision timings, action changes, and fallbacks. Search tries up to three
policy choices at idle and battle prompts. Each branch stops after three
more friendly decisions, a turn change, or a terminal result. The search
worker falls back to the policy argmax on error or after the 1.5 s budget.

This is a perfect-information upper-bound experiment. Replay preserves the
original hidden deal and future deck order. Changing the seed can invalidate
historical responses. Live Dueling Nexus search instead reconstructs the current
position from the bridge observation and samples hidden cards from that board.

On the development CPU, creating, replaying, verifying, and closing a Sky
Striker branch averaged 5.4 ms at the initial prompt, 9.2 ms after 32
responses, and 13.6 ms after 64 responses.

The 256-game CPU run with seed 20261130 and checkpoint `f336dc7abc8a…`
finished 137–119 for search (53.5%, 95% CI 47.4%–59.5%). Search won 53 of
128 games going first and 84 of 128 going second. Decision time averaged
21.25 ms on the search seat and 5.01 ms on the greedy seat (13.30 ms
overall). Eligible decisions averaged 101.50 ms, with 678 changed actions
and zero fallbacks across 4,601 attempts. The interval includes 50%, so
search remains an offline experiment.

For the follow-up variants, run the tracked `scripts/battle.py` with
`--search` from `external/ygo-agent/scripts` so the engine can load card
scripts. Add these flags cumulatively to compare each change.

| Flags added | Search behavior |
|---|---|
| `--search-next-turn` | Score the first decision after the root player's next turn begins, with a cap of 60 decisions including the candidate move. |
| `--search-stochastic` | Try up to six candidates, with four rollouts each. Sample commands and effect responses at temperature 0.5 and average leaf scores. Card selections stay greedy. |
| `--search-chains` | Include chain responses as search roots. |

Each run reports win counts, the Wilson interval, decision latency, and
fallback counts. The default decision budget is 1.5 seconds. The
`--search-budget` override is available for offline timing experiments.

### Offline expert iteration

Pass `--search-targets /path/to/new-directory` to the tracked battle script
to play search on both seats and save successful teacher decisions. Each
completed game stores observations, pre-decision recurrent carries, and
one-hot distributions over the search-selected actions. For the prototype,
use `--search-next-turn --num-episodes 12 --seed 918276`.

With the same card-text table and model settings as the teacher, run:

```bash
YGO_CARD_TEXT="$PWD/pools/card_text_tcg.npy" JAX_PLATFORMS=cpu \
  external/venv/bin/python -m yuginath.search_distill \
  BASE.flax_model /path/to/targets STUDENT.flax_model
```

The distillation loss is cross-entropy against the teacher targets. The
optimizer updates only the policy head, which lets the student reuse the
saved carries because its encoder and LSTM weights match the teacher's.
The 12-game Sky Striker batch produced 374 targets. After three epochs,
the student went 130–126 (50.8%, 95% CI 44.7%–56.8%) against checkpoint
`c09373461670…` over 256 held-out games with greedy play on both seats.

### Sky Striker follow-up results

CPU mirror matches used checkpoint `c09373461670…`, seed 20261130, and
the same 1.5 s budget. Decision time includes policy and search inference,
excluding the engine step that applies the chosen move.

| Variant | Wins / games | Win rate (95% Wilson CI) | Mean ms / decision (both seats) | Mean ms / eligible search |
|---|---:|---:|---:|---:|
| Original look-ahead | 560 / 1,024 | 54.7% (51.6%–57.7%) | 13.37 | 102.15 |
| Next turn | 226 / 256 | 88.3% (83.8%–91.7%) | 51.73 | 487.53 |

Both completed runs logged zero fallbacks. Next-turn search cleared the
52% lower-bound gate for expert iteration. These are perfect-information
offline results. The student did not show a measurable advantage.

The stochastic and chain comparisons were interrupted for shutdown. Their
partial logs are under `runs/search-followup/`. Restart from the original
seeds because the evaluator aggregates final timing counters in memory:

```bash
cd /home/carrie/Projects/YugiNath
mv runs/search-followup/stochastic.log runs/search-followup/stochastic-partial.log
mv runs/search-followup/chains.log runs/search-followup/chains-partial.log
bash runs/search-followup/run.sh stochastic 6-7 256 --search-next-turn --search-stochastic
bash runs/search-followup/run.sh chains 2-3 256 --search-next-turn --search-stochastic --search-chains
```
