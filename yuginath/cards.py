"""The TCG card vocabulary and deck-building pools.

    python3 -m yuginath cards build

Writes two kinds of file from the engine's card database (mycard's cards.cdb),
its card scripts and YGOPRODeck's public card data:

- pools/code_list_tcg.txt: every TCG card the engine can play (released in the
  TCG, with a script if it has an effect), plus tokens. This is the model's
  card vocabulary. The old 864-card list comes first in its original order, so
  older checkpoints carry over (see yuginath/grow_vocab.py). New cards are only
  ever appended, so a checkpoint keeps working as the list grows.
- pools/<archetype>.txt: what deck evolution may swap in for a deck, e.g.
  pools/toon.txt: the archetype's cards, YGOPRODeck's staples, and every card
  already in the deck or its side deck, minus anything forbidden in the TCG.

The model's embedding table has room for EMBEDDINGS cards (config:
train.num_embeddings), so the list must stay below that.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import urllib.request
from pathlib import Path

EMBEDDINGS = 16384
TYPE_TOKEN = 0x4000
TYPE_NORMAL = 0x10
YGOPRODECK = "https://db.ygoprodeck.com/api/v7/cardinfo.php"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "yuginath"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def ygoprodeck(cache: Path, refresh: bool = False) -> list[dict]:
    """All cards with release dates and ban status (one request, cached)."""
    if refresh or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(fetch_json(YGOPRODECK + "?misc=yes")))
    return json.loads(cache.read_text())["data"]


def build(cfg: dict, a) -> int:
    root = Path(cfg["train"]["ygo_agent_dir"])
    db = sqlite3.connect(root / "assets/locale/en/cards.cdb")
    scripts = root / "scripts/script"
    today = dt.date.today().isoformat()
    cache = Path(cfg["run"]["runs_dir"]) / "cards" / "ygoprodeck.json"
    cards = ygoprodeck(cache, a.refresh)
    tcg_released = set()
    forbidden = set()
    for c in cards:
        m = (c.get("misc_info") or [{}])[0]
        if m.get("tcg_date") and m["tcg_date"] <= today:
            tcg_released.add(c["id"])
        if (c.get("banlist_info") or {}).get("ban_tcg") == "Forbidden":
            forbidden.add(c["id"])

    old = [line.split() for line in Path("pools/code_list.txt").read_text().splitlines() if line.strip()]
    order = [int(r[0]) for r in old]
    seen = set(order)
    rows = db.execute("SELECT id, ot, alias, type FROM datas ORDER BY id").fetchall()
    added = []
    for code, ot, alias, typ in rows:
        if code in seen or alias:  # alias: alternate artwork; the engine plays the original
            continue
        token = bool(typ & TYPE_TOKEN)
        has_script = (scripts / f"c{code}.lua").exists()
        if not token and not (ot & 2 and code in tcg_released):
            continue
        if not token and not has_script and not typ & TYPE_NORMAL:
            continue  # an effect card the engine can't run
        added.append(code)
    codes = order + added
    if len(codes) > EMBEDDINGS:
        raise SystemExit(f"{len(codes)} cards don't fit the model's {EMBEDDINGS} card slots")
    lines = [f"{c} {1 if (scripts / f'c{c}.lua').exists() else 0}" for c in codes]
    out = Path("pools/code_list_tcg.txt")
    if out.exists():
        before = [line.split()[0] for line in out.read_text().splitlines() if line.strip()]
        if [line.split()[0] for line in lines[: len(before)]] != before:
            # Never reorder: checkpoints index cards by position. Keep the old
            # order and append anything new at the end.
            keep = set(before)
            lines = [f"{c} {1 if (scripts / f'c{c}.lua').exists() else 0}" for c in map(int, before)]
            lines += [f"{c} {1 if (scripts / f'c{c}.lua').exists() else 0}" for c in codes if str(c) not in keep]
    out.write_text("\n".join(lines) + "\n")
    print(f"{out}: {len(lines)} cards ({len(added)} beyond the original 864); room for {EMBEDDINGS}")

    if a.pool:
        write_pool(cfg, cards, forbidden, set(int(line.split()[0]) for line in lines), a.pool, a.deck)
    return 0


def write_pool(cfg, cards, forbidden, vocab, archetype, deck_path):
    from yuginath.deck import read_ydk

    staples = {c["id"] for c in fetch_json(YGOPRODECK + "?staple=yes")["data"]}
    arch = {c["id"] for c in cards if (c.get("archetype") or "").lower() == archetype.lower()
            or archetype.lower() in c["name"].lower()}
    deck = read_ydk(deck_path) if deck_path else None
    mine = set(deck.main + deck.extra + deck.side) if deck else set()
    names = {c["id"]: c["name"] for c in cards}
    extra_frames = {"fusion", "synchro", "xyz", "link", "fusion_pendulum", "synchro_pendulum", "xyz_pendulum"}
    is_extra = {c["id"] for c in cards if c.get("frameType") in extra_frames}
    pool = sorted(((arch | staples | mine) & vocab) - forbidden)
    out = Path(f"pools/{archetype.lower().replace(' ', '_')}.txt")
    out.write_text(
        f"# Deck-evolution pool for {archetype}: the archetype, YGOPRODeck staples and the deck's own cards,\n"
        "# TCG-released, in the model's vocabulary, not forbidden. Built by `python -m yuginath cards build`.\n"
        "# Format: <code> <main|extra>  # name\n"
        + "".join(f"{c} {'extra' if c in is_extra else 'main'}  # {names.get(c, '')}\n" for c in pool)
    )
    print(f"{out}: {len(pool)} cards ({len(arch & vocab)} {archetype}, {len(staples & vocab)} staples)")


def add_parser(sub) -> None:
    c = sub.add_parser("cards", help="build the TCG card vocabulary and deck pools")
    cs = c.add_subparsers(dest="cards_cmd", required=True)
    b = cs.add_parser("build", help="write pools/code_list_tcg.txt (and a deck pool with --pool)")
    b.add_argument("--refresh", action="store_true", help="download YGOPRODeck's data again")
    b.add_argument("--pool", help="also write pools/<archetype>.txt, e.g. --pool Toon")
    b.add_argument("--deck", help="deck whose cards always go in the pool")


def main(cfg: dict, a) -> int:
    return build(cfg, a)
