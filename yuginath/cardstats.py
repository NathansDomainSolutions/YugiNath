"""Card win/loss stats: which cards show up on the winning side, and which on the losing side.

Every finished game adds one point to each card that appeared in it (in a hand,
on the field, in a graveyard or banished): to WON if that card's side won, to
LOST if it lost. A card's place on the chart is WON / (WON + LOST).

Two sources, neither of which slows training down:

- Dueling Nexus games: the bot server already keeps every board the model saw,
  so it counts the cards when a game ends (yuginath/nexus_server.py).
- A watcher (`python -m yuginath cardstats watch`) that plays the current best
  model against the training decks on the CPU at the lowest priority, so it
  only uses spare cycles.

    python3 -m yuginath cardstats html     # write runs/cardstats/cards.html
    python3 -m yuginath cardstats top      # best and worst cards in the terminal

Counts live in runs/cardstats/<source>.json, one file per source so two writers
never clash.
"""

from __future__ import annotations

import html
import json
import math
import os
import sqlite3
import subprocess
import time
from pathlib import Path

STATS = Path("runs/cardstats")
# Location ids in the model's card features (ygoenv's location2id, deck = 1).
SEEN_LOCATIONS = {2, 3, 4, 5, 6}  # hand, monster zone, spell & trap zone, graveyard, banished


def code_list(path: str | Path) -> list[int]:
    return [int(line.split()[0]) for line in Path(path).read_text().splitlines() if line.strip()]


def cards_seen(cards_steps, codes: list[int]) -> tuple[set[int], set[int]]:
    """Card codes on each side across a game's observations (numpy, cheap).

    cards_steps: (T, 160, 41) uint8 card features, from the point of view of one
    player throughout (column 4: 0 = that player's card, 1 = the opponent's).
    """
    import numpy as np

    x = np.asarray(cards_steps).reshape(-1, cards_steps.shape[-1])
    ids = x[:, 0].astype(np.int32) * 256 + x[:, 1]
    keep = (ids > 0) & np.isin(x[:, 2], list(SEEN_LOCATIONS))
    mine, theirs = set(), set()
    for cid, side in set(zip(ids[keep].tolist(), x[keep, 4].tolist())):
        if 0 < cid <= len(codes):
            (mine if side == 0 else theirs).add(codes[cid - 1])
    return mine, theirs


def record(source: str, winners: set[int], losers: set[int]) -> None:
    """Add one game: +1 WON to every winner-side card, +1 LOST to every loser-side card."""
    STATS.mkdir(parents=True, exist_ok=True)
    path = STATS / f"{source}.json"
    data = json.loads(path.read_text()) if path.exists() else {"games": 0, "cards": {}}
    data["games"] += 1
    for code in winners:
        data["cards"].setdefault(str(code), [0, 0])[0] += 1
    for code in losers:
        data["cards"].setdefault(str(code), [0, 0])[1] += 1
    data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def merged() -> tuple[dict[int, list[int]], int, dict[str, int]]:
    cards: dict[int, list[int]] = {}
    games, per_source = 0, {}
    for path in sorted(STATS.glob("*.json")):
        data = json.loads(path.read_text())
        games += data.get("games", 0)
        per_source[path.stem] = data.get("games", 0)
        for code, (w, l) in data.get("cards", {}).items():
            c = cards.setdefault(int(code), [0, 0])
            c[0] += w
            c[1] += l
    return cards, games, per_source


def card_names(db_path: str | Path, codes) -> dict[int, tuple[str, int]]:
    db = sqlite3.connect(db_path)
    out = {}
    for code in codes:
        r = db.execute("SELECT t.name, d.type FROM texts t JOIN datas d ON d.id = t.id WHERE t.id = ?", (code,)).fetchone()
        out[code] = (r[0], r[1]) if r else (str(code), 0)
    return out


def kind(t: int) -> str:
    return "Monster" if t & 1 else "Spell" if t & 2 else "Trap" if t & 4 else "?"


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>YugiNath card win rates</title>
<style>
  :root { --surface:#ffffff; --ink:#1f1f1f; --muted:#6b6b6b; --grid:#e6e6e6; --lose:#ec4647; --win:#257de0; --mid:#9a9a9a; }
  @media (prefers-color-scheme: dark) { :root { --surface:#191919; --ink:#ececec; --muted:#a3a3a3; --grid:#2e2e2e; --lose:#eb6263; --win:#338ced; --mid:#8a8a8a; } }
  body { margin:0; padding:24px; font:14px/1.45 system-ui, sans-serif; background:var(--surface); color:var(--ink); }
  h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 16px; }
  .controls { display:flex; gap:16px; align-items:center; margin-bottom:8px; color:var(--muted); }
  svg { width:100%; height:auto; display:block; }
  .axis text { fill:var(--muted); font-size:12px; } .grid line { stroke:var(--grid); }
  .pole { font-weight:700; font-size:13px; } .pole.l { fill:var(--lose); } .pole.w { fill:var(--win); }
  circle { stroke:var(--surface); stroke-width:2; cursor:pointer; }
  circle:hover { stroke:var(--ink); }
  #tip { position:fixed; pointer-events:none; background:var(--surface); color:var(--ink); border:1px solid var(--grid);
         border-radius:6px; padding:6px 8px; font-size:12px; box-shadow:0 2px 8px rgba(0,0,0,.15); display:none; }
  table { border-collapse:collapse; margin-top:24px; width:100%; } th, td { text-align:left; padding:4px 8px; border-bottom:1px solid var(--grid); }
  th { cursor:pointer; color:var(--muted); font-weight:600; } td.n { text-align:right; font-variant-numeric:tabular-nums; }
</style></head><body>
<h1>Card win rates</h1>
<p class="sub">__SUB__</p>
<div class="controls"><label>Show cards seen in at least <input id="min" type="number" min="1" value="__MIN__" style="width:4em"> games</label>
<span id="count"></span></div>
<svg id="chart" viewBox="0 0 1000 520" role="img" aria-label="Each card's win rate against how often it was seen"></svg>
<div id="tip"></div>
<details><summary>Table</summary><table id="tbl"><thead><tr><th data-k="name">Card</th><th data-k="kind">Type</th>
<th data-k="w" class="n">Won</th><th data-k="l" class="n">Lost</th><th data-k="r" class="n">Win rate</th></tr></thead><tbody></tbody></table></details>
<script>
const DATA = __DATA__;
const W = 1000, H = 520, L = 56, R = 24, T = 28, B = 48;
const svg = document.getElementById('chart'), tip = document.getElementById('tip');
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function mix(a, b, t) { const p = h => [1,3,5].map(i => parseInt(h.slice(i, i+2), 16));
  const x = p(a), y = p(b); return '#' + x.map((v, i) => Math.round(v + (y[i] - v) * t).toString(16).padStart(2, '0')).join(''); }
function color(r) { return r < .5 ? mix(css('--lose'), css('--mid'), r / .5) : mix(css('--mid'), css('--win'), (r - .5) / .5); }
function draw() {
  const min = +document.getElementById('min').value || 1;
  const pts = DATA.filter(d => d.w + d.l >= min);
  document.getElementById('count').textContent = pts.length + ' cards';
  const maxN = Math.max(2, ...pts.map(d => d.w + d.l));
  const x = r => L + r * (W - L - R), y = n => H - B - (Math.log(n) / Math.log(maxN)) * (H - T - B);
  let s = '<g class="grid">';
  for (const r of [0, .25, .5, .75, 1]) s += `<line x1="${x(r)}" x2="${x(r)}" y1="${T}" y2="${H-B}"/>`;
  s += '</g><g class="axis">';
  for (const r of [0, .25, .5, .75, 1]) s += `<text x="${x(r)}" y="${H-B+18}" text-anchor="middle">${r*100}%</text>`;
  for (let n = 1; n <= maxN; n *= 10) s += `<text x="${L-8}" y="${y(n)+4}" text-anchor="end">${n}</text>`;
  s += `<text x="${L-40}" y="${T-10}">games seen</text>`;
  s += `<text class="pole l" x="${L}" y="${H-6}">◀ LOSE</text><text class="pole w" x="${W-R}" y="${H-6}" text-anchor="end">WIN ▶</text></g>`;
  pts.sort((a, b) => (b.w + b.l) - (a.w + a.l));
  for (const d of pts) { const n = d.w + d.l, r = d.w / n;
    s += `<circle cx="${x(r).toFixed(1)}" cy="${y(n).toFixed(1)}" r="${Math.max(4, Math.min(12, 3 + Math.sqrt(n) / 2)).toFixed(1)}" fill="${color(r)}" data-i="${DATA.indexOf(d)}"/>`; }
  svg.innerHTML = s;
}
svg.addEventListener('mousemove', e => { const c = e.target.closest('circle');
  if (!c) { tip.style.display = 'none'; return; }
  const d = DATA[+c.dataset.i], n = d.w + d.l;
  tip.innerHTML = `<b>${d.name}</b> (${d.kind})<br>won ${d.w}, lost ${d.l} &middot; <b>${(100 * d.w / n).toFixed(1)}%</b>`;
  tip.style.display = 'block'; tip.style.left = (e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; });
svg.addEventListener('mouseleave', () => tip.style.display = 'none');
document.getElementById('min').addEventListener('input', draw);
let sortK = 'r', asc = false;
function table() { const rows = DATA.map(d => ({...d, r: d.w / (d.w + d.l)}));
  rows.sort((a, b) => (a[sortK] > b[sortK] ? 1 : -1) * (asc ? 1 : -1));
  document.querySelector('#tbl tbody').innerHTML = rows.map(d =>
    `<tr><td>${d.name}</td><td>${d.kind}</td><td class="n">${d.w}</td><td class="n">${d.l}</td><td class="n">${(100*d.r).toFixed(1)}%</td></tr>`).join(''); }
document.querySelectorAll('th').forEach(th => th.onclick = () => { asc = sortK === th.dataset.k ? !asc : false; sortK = th.dataset.k; table(); });
draw(); table();
</script></body></html>
"""


def write_html(cfg: dict, min_games: int = 5) -> Path:
    cards, games, per_source = merged()
    names = card_names(Path(cfg["train"]["ygo_agent_dir"]) / "assets/locale/en/cards.cdb", cards)
    data = [{"name": names[c][0], "kind": kind(names[c][1]), "w": w, "l": l} for c, (w, l) in cards.items() if w + l]
    sources = ", ".join(f"{n} from {s}" for s, n in per_source.items()) or "no games yet"
    sub = (f"{games} games ({sources}). Each card gets a point on the WON or LOST side for every game it appeared in; "
           f"its position is won ÷ (won + lost). Updated {time.strftime('%Y-%m-%d %H:%M')}; this page reloads every minute.")
    out = STATS / "cards.html"
    STATS.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", json.dumps(data)).replace("__SUB__", html.escape(sub))
                   .replace("__MIN__", str(min_games)))
    return out


def top(cfg: dict, a) -> int:
    cards, games, _ = merged()
    names = card_names(Path(cfg["train"]["ygo_agent_dir"]) / "assets/locale/en/cards.cdb", cards)
    rows = [(w / (w + l), w, l, names[c][0]) for c, (w, l) in cards.items() if w + l >= a.min_games]
    rows.sort(reverse=True)
    print(f"{games} games, {len(rows)} cards seen in {a.min_games}+ of them")
    for title, part in (("Most often on the winning side", rows[: a.n]), ("Most often on the losing side", rows[-a.n:][::-1])):
        print(f"\n{title}:")
        for r, w, l, name in part:
            print(f"  {r:6.1%}  {w:>5} won {l:>5} lost  {name}")
    return 0


def watch(cfg: dict, a) -> int:
    """Run the background watcher with ygo-agent's Python at the lowest priority."""
    py = os.environ.get("YUGINATH_YGO_PYTHON") or cfg["train"]["python"]
    py = str(Path(py).absolute()) if os.sep in py else py
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    cmd = ["nice", "-n", "19", py, "-m", "yuginath.cardstats_watch",
           "--decks", cfg["train"].get("opponent_decks") or "", "--champion", cfg["run"]["champion"],
           "--code-list", cfg["train"]["code_list_file"], "--ygo-agent", cfg["train"]["ygo_agent_dir"],
           "--num-embeddings", str(cfg["train"].get("num_embeddings") or 0), "--envs", str(a.envs)]
    return subprocess.call(cmd, env=env)


def add_parser(sub) -> None:
    c = sub.add_parser("cardstats", help="which cards end up on the winning or losing side")
    cs = c.add_subparsers(dest="cardstats_cmd", required=True)
    h = cs.add_parser("html", help="write runs/cardstats/cards.html")
    h.add_argument("--min-games", type=int, default=5)
    t = cs.add_parser("top", help="best and worst cards")
    t.add_argument("--min-games", type=int, default=20)
    t.add_argument("-n", type=int, default=15)
    w = cs.add_parser("watch", help="play games on spare CPU and count cards, until Ctrl+C")
    w.add_argument("--envs", type=int, default=8)


def main(cfg: dict, a) -> int:
    if a.cardstats_cmd == "html":
        print(write_html(cfg, a.min_games))
        return 0
    if a.cardstats_cmd == "top":
        return top(cfg, a)
    return watch(cfg, a)
