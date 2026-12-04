import re,glob,collections,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
t=collections.defaultdict(lambda:[0,0])
for f in glob.glob("*.log"):
    L=[l for l in open(f) if l.startswith("Completed")]
    if L:
        m=re.match(r"Completed (\d+)/\d+ games, wins=\[(\d+), (\d+)\]",L[-1]); v=f.rsplit("-",1)[0]
        t[v][0]+=int(m[2])+int(m[3]); t[v][1]+=int(m[1])
for v,(w,g) in sorted(t.items()): print(f"{v}: search won {w}/{g} = {100*w/max(g,1):.0f}%")
