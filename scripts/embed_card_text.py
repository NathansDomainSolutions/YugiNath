"""Embed every card's text once (MiniLM, 384-d) for the model's card-text input.

Row i+1 = line i of the code list; row 0 (unknown card) and padding stay zero.
  <python with sentence-transformers> scripts/embed_card_text.py CODE_LIST CARDS_CDB OUT.npy [N_EMBED]
"""
import sqlite3, sys
import numpy as np
from sentence_transformers import SentenceTransformer

code_list, cdb, out = sys.argv[1:4]
n_embed = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
codes = [int(l.split()[0]) for l in open(code_list) if l.strip()]
db = sqlite3.connect(cdb)
texts = {i: (n, d) for i, n, d in db.execute("select id,name,desc from texts")}
alias = {i: a for i, a in db.execute("select id,alias from datas") if a}
docs = []
for c in codes:
    n, d = texts.get(c) or texts.get(alias.get(c, -1), ("", ""))
    docs.append(f"{n}. {d}".strip())
missing = sum(1 for d in docs if d in ("", "."))
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
e = model.encode(docs, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
table = np.zeros((n_embed + 1, e.shape[1]), np.float32)
table[1:len(codes) + 1] = e
np.save(out, table)
print(f"{len(codes)} cards, {missing} without text -> {out} {table.shape}")
