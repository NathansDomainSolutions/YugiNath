# Community ledger

`ledger.jsonl` is the shared model's whole training history: one line per
accepted training run, oldest first. Line 1 is the genesis model; every later line
started from the model on the line before it.

**The bot cannot be trained on the same problem twice.** A problem is the deck plus
the game seeds the trainer plays. ygo-agent's trainer turns `--seed` into a "real
seed", and environment *i* of actor thread *t* then plays from `real + t*envs + i`
(evaluation games start 100,000 higher). Every line records those ranges, and no new
line may reuse a seed or overlap any recorded range. Two runs that shared seeds would
replay the same shuffles and the same games; with this rule, every run is new practice.

| Field | Meaning |
|---|---|
| `n` | line number, starting at 1, no gaps |
| `id` | `p-` + the first 12 hex of sha256(`deck:seed`) |
| `contributor` | who trained it |
| `date` | when it finished (UTC) |
| `deck` | fingerprint of the champion deck it trained on |
| `seed` | the `--seed` given to ygo-agent's `cleanba.py` |
| `seed_ranges` | `[lo, hi)` game-seed ranges that run played: training, then evaluation |
| `base_model` | sha256 of the model it started from (the previous line's `model`) |
| `model` | sha256 of the model it produced |
| `model_url` | where the contributor uploaded it. After merge it's also in the `community-models` release |
| `model_bytes` | file size |
| `iterations`, `timesteps` | how much PPO training it did |
| `settings` | the trainer settings, which set how many environments (and so seeds) it used |
| `eval` | games and win rate of the new model against `base_model`, half going first. It must be at least 50% |

Don't edit this file by hand. `python -m yuginath community contribute --submit`
writes your line and opens the pull request, and CI runs
`python -m yuginath community check` on it.
