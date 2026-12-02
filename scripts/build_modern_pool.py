"""Build a modern opponent pool from YGOPRODeck JSON (untrusted data, parsed only)."""
import collections, glob, json, os, re, sys, time, urllib.request

D = sys.argv[1]            # folder with p*.json and q_*.json
OUT = sys.argv[2]          # new pool folder
OLD = sys.argv[3]          # old pool folder (for Haven's Meta_* lists)
REPO = "/home/carrie/Projects/YugiNath"

flag = dict(l.split()[:2] for l in open(f"{REPO}/pools/code_list_tcg.txt") if l.strip())
scripts = {f[1:-4] for f in os.listdir(f"{REPO}/external/ygo-agent/scripts/script")
           if f.startswith("c") and f.endswith(".lua")}

decks = {}
for f in sorted(glob.glob(f"{D}/p*.json")):
    for d in json.load(open(f)):
        decks[d["pretty_url"]] = d
picks = {"q_Dogmatika.json": ["Dogmatika Regenesis"], "q_Regenesis.json": ["Regenesis"],
         "q_Exodia.json": ["Raise Moon Exodia November 2026", "EXODIA, OBLITERATE!"]}
for fn, names in picks.items():
    for d in json.load(open(f"{D}/{fn}")):
        if d["deck_name"] in names and (d["format"] != "Tournament Meta Decks" or d.get("tournamentName")):
            decks[d["pretty_url"]] = d

def cards(d, key):
    return [str(c) for c in json.loads(d.get(key) or "[]")]

allc = sorted({c for d in decks.values() for k in ("main_deck", "extra_deck") for c in cards(d, k)})
info = {}
for i in range(0, len(allc), 40):
    url = "https://db.ygoprodeck.com/api/v7/cardinfo.php?id=" + ",".join(allc[i:i + 40])
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        data = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    except Exception as e:
        print("lookup failed", e); data = []
    for c in data:
        for img in c.get("card_images", []):
            info[str(img["id"])] = (str(c["id"]), c["type"], c["name"])
        info[str(c["id"])] = (str(c["id"]), c["type"], c["name"])
    time.sleep(0.3)

def resolve(c):
    """Base id the engine knows, or None."""
    cands = [c] + ([info[c][0]] if c in info else [])
    for x in cands:
        if x in flag and (x in scripts or "Normal" in info.get(x, ("", "", ""))[1]):
            return x
    return None

def family(name):
    n = name.lower()
    for key in ("angelechy", "elfnote", "dogmatika", "regenesis", "exodia", "unchained", "maliss", "toon",
                "radiant typhoon", "witchcrafter", "clown", "memento", "sacred beasts", "phantom knights",
                "blue-eyes", "mermail", "magnet", "r.b.", "hero", "tri-brigade", "ryzeal"):
        if key in n:
            return key
    return re.sub(r"[^a-z]+", "-", n).strip("-")

cap = collections.Counter(); limit = {"angelechy": 3, "elfnote": 3, "dogmatika": 2, "regenesis": 1, "exodia": 2}
os.makedirs(OUT, exist_ok=True)
kept, dropped = [], collections.Counter()
for d in sorted(decks.values(), key=lambda d: d["deck_name"]):
    main = [resolve(c) for c in cards(d, "main_deck")]
    extra = [resolve(c) for c in cards(d, "extra_deck")]
    if None in main or None in extra or len(main) < 40:
        bad = {info.get(c, (c, "", c))[2] for c in cards(d, "main_deck") + cards(d, "extra_deck") if resolve(c) is None}
        dropped[d["deck_name"]] += 1
        continue
    fam = family(d["deck_name"])
    if cap[fam] >= limit.get(fam, 2):
        continue
    cap[fam] += 1
    fn = re.sub(r"[^A-Za-z0-9]+", "", d["deck_name"])[:40] + f"_{cap[fam]}.ydk"
    with open(f"{OUT}/{fn}", "w") as f:
        f.write("#created by yuginath from ygoprodeck\n#main\n" + "\n".join(main) +
                "\n#extra\n" + "".join(c + "\n" for c in extra) + "!side\n")
    kept.append(fn)

# Haven's decks: 6 copies each, except Maliss / Unchained at standard weight (1).
for f in sorted(os.listdir(OLD)):
    if not f.startswith("Meta_"):
        continue
    weight_one = ("Maliss" in f or "Unchained" in f)
    if weight_one and not f.endswith("_1.ydk"):
        continue
    with open(f"{OLD}/{f}") as src, open(f"{OUT}/{f}", "w") as dst:
        dst.write(src.read())
    kept.append(f)

print("kept", len(kept)); print("\n".join(sorted(kept)))
print("dropped (unsupported cards):", dict(dropped))
