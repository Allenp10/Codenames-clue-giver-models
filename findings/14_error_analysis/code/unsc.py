import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import csv
import numpy as np, pandas as pd
from semantics import Lexicon, find_swow, STOPWORDS, legal_candidates
lex = Lexicon.load(space="swow", casefold=True)
D = pd.read_csv("clues.csv", keep_default_na=False, na_values=[""]); U = D[~D.scorable].copy()
sw = pd.read_csv(find_swow("R123"), sep="\t", keep_default_na=False, quoting=csv.QUOTE_NONE)
sw["c"] = sw.cue.str.lower().str.replace(" ", ""); sw["r"] = sw.response.str.lower().str.replace(" ", "").str.replace("'", "")
scol = [c for c in sw.columns if c.lower().endswith("strength")][0]
cues = set(sw.c); resp = set(sw.r)
fw = sw.groupby(["c", "r"])[scol].sum()
import run_spec
items, rows, log = run_spec.build_items(lex, "drop", True); by = {int(r): it for r, it in zip(rows, items)}
out = []
for r in U.itertuples():
    it = by[r.row]; c = r.clue.replace("'", ""); T = r.targets.split("+")
    inlex = c in lex.idx
    why = "stopword" if c in STOPWORDS else ("not in vocabulary" if not inlex else ("illegal (shares a stem with a board word)" if lex.idx[c] not in set(it.cand) else "?"))
    f = [float(fw.get((t, c), 0)) for t in T]; b = [float(fw.get((c, t), 0)) for t in T]
    out.append(dict(row=r.row, targets=r.targets, clue=r.clue, why=why, swow_cue=c in cues, swow_resp=c in resp, n=len(T),
                    n_fwd=sum(x > 0 for x in f), n_back=sum(x > 0 for x in b), fwd_max=max(f), n_dir=sum((x > 0) or (y > 0) for x, y in zip(f, b))))
O = pd.DataFrame(out); O.to_csv("unscorable.csv", index=False)
print(O.why.value_counts().to_string())
print("in raw SWOW as cue %.2f, as response %.2f, either %.2f" % (O.swow_cue.mean(), O.swow_resp.mean(), (O.swow_cue | O.swow_resp).mean()))
print("direct assoc (raw SWOW, any case) to >=1 target: fwd %.2f, fwd or back %.2f; to all targets %.2f" % ((O.n_fwd > 0).mean(), (O.n_dir > 0).mean(), (O.n_dir == O.n).mean()))
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(O[["targets", "clue", "why", "swow_cue", "swow_resp", "n_fwd", "n_back", "fwd_max"]].round(3).to_string(index=False))
