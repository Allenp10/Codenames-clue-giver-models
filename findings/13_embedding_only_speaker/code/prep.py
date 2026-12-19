"""Build everything the embedding-only speaker needs (read-only on the project code).
Writes prep.pkl: the 673 final-config turns, their folds, and two candidate settings.
  narrow = the exact legal candidate set B+ uses (SWOW lexicon, spaCy vectors from lexicon_lg.npz)
  wide   = top-N most frequent lower-cased spaCy words + the SWOW lexicon (+ the turn's own clue if it has a vector)
"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import sys, os, pickle, re
sys.dont_write_bytecode = True
CM = ROOT
import numpy as np, pandas as pd
from semantics import Lexicon, STOPWORDS
import run_spec

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
CASE = sys.argv[2] if len(sys.argv) > 2 else "best"      # best = most frequent casing's vector; lower = lower-case first
lex = Lexicon.load(space="swow", casefold=True)
items, rows, log = run_spec.build_items(lex, "drop", True)
tests = run_spec.splits(rows, "cv5")
fold = np.zeros(len(rows), int)
for f, te in enumerate(tests): fold[te] = f
tab = pd.read_csv(os.path.join(CM, "data", "team_split", "rows.csv")).set_index("original_index")
grp = tab.leakage_group.reindex(rows).to_numpy()
print(log, np.bincount(fold))

import spacy
V = spacy.load("en_core_web_lg", disable=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"]).vocab
tbl = pickle.load(open("rows.pkl", "rb"))            # lower -> [(kind, prob, vector row, orth)]
def pick(l):
    v = tbl[l]
    if CASE == "lower":
        v = sorted(v, key=lambda x: (x[0], -x[1]))
    else:
        v = sorted(v, key=lambda x: -x[1])
    return v[0][2]
maxp = {l: max(p for _, p, _, _ in v) for l, v in tbl.items()}
top = sorted(maxp, key=lambda l: -maxp[l])[:N]
clues = [next(iter(it.clues)).lower() for it in items]
words = list(dict.fromkeys(top + [w for w in lex.words if w in tbl] + [c for c in clues if c in tbl]))
base = set(top) | set(lex.words)                      # vocabulary defined without looking at the clues
idx = {w: i for i, w in enumerate(words)}
D = V.vectors.data
E = np.stack([D[pick(w)] for w in words]).astype(np.float32)
# board words keep the lower-case vector, as in lexicon_lg.npz
bw = sorted({w for it in items for w in it.board})
for w in bw:
    E[idx[w]] = lex.E_vec[lex.idx[w]]
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
lp = np.array([maxp[w] for w in words], np.float32)
in_base = np.array([w in base for w in words])
fz = (lp - lp[in_base].mean()) / lp[in_base].std()
stop = np.array([w in STOPWORDS for w in words])

def legal_wide(board):
    keep = in_base & ~stop
    for b in board:
        keep[idx[b]] = False
    if True:   # same crude stem rule as semantics.legal_candidates
        bl = [b for b in board if len(b) >= 4]
        for i in np.where(keep)[0]:
            w = words[i]
            if len(w) >= 4 and any(w.startswith(b) or b.startswith(w) for b in bl):
                keep[i] = False
    return keep

out, cache = [], {}
for k, it in enumerate(items):
    c = clues[k]; board = it.board; n = len(it.targets)
    key = tuple(sorted(board))
    if key not in cache: cache[key] = legal_wide(board)
    keep = cache[key].copy()
    pos_w = -1; added = False
    if c in idx and c not in board:
        if not keep[idx[c]]: keep[idx[c]] = True; added = True
        cand = np.where(keep)[0]; pos_w = int(np.searchsorted(cand, idx[c]))
    else:
        cand = np.where(keep)[0]
    Sw = (E[cand] @ E[[idx[b] for b in board]].T).astype(np.float16)
    d = dict(row=int(rows[k]), fold=int(fold[k]), group=grp[k], n=n, na=len(it.assassins), clue=c, targets="+".join(it.targets),
             scorable=len(it.clue_pos) > 0,
             # narrow setting: B+'s own candidates, spaCy vectors
             Sn=it.S_vec.astype(np.float16), fn=lex.logfreq[it.cand].astype(np.float32),
             pos_n=int(it.clue_pos[0]) if len(it.clue_pos) else -1,
             Sw=Sw, fw=fz[cand], pos_w=pos_w, added=added, cand_w=cand.astype(np.int32),
             cand_n=it.cand.astype(np.int32))
    out.append(d)
pickle.dump(dict(items=out, words=words, lexwords=lex.words, N=N, CASE=CASE), open(f"prep_{N}_{CASE}.pkl", "wb"), protocol=4)
print("wide vocab", len(words), "base", int(in_base.sum()), "mean legal", np.mean([len(d["cand_w"]) for d in out]))
print("excluded turns", sum(not d["scorable"] for d in out), "covered in wide", sum((not d["scorable"]) and d["pos_w"] >= 0 for d in out),
      "scored covered in wide", sum(d["scorable"] and d["pos_w"] >= 0 for d in out), "of", sum(d["scorable"] for d in out))
