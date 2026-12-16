"""Published Table 2 (Kumar & Hawkins 2025) next to reruns at the published parameters,
softmax over the full 12,218-word vocabulary, levels = speaker-RT tertiles as in experiment1.Rmd.
usage: python levels_table.py <exp dir> <out dir>"""
import sys, os
import numpy as np, pandas as pd
exp, out = sys.argv[1:3]
B = 2 ** np.arange(14)
vocab = list(pd.read_csv(f"{exp}/model_input/vocab.csv", keep_default_na=False).Word); vidx = {w: i for i, w in enumerate(vocab)}
o = np.load(f"{out}/ours_theirwalks_logp.npz", allow_pickle=True); wp, clue = o["wordpair"], o["clue"]
rl = pd.read_csv(f"{exp}/raw_listener.csv"); rl = rl.assign(wordpair=rl.Word1 + "-" + rl.Word2)
g = rl.groupby("wordpair")["Player1.RT"].mean().reset_index()
r = g["Player1.RT"].rank(method="first").values
lev = dict(zip(g.wordpair, np.array(["Easy", "Medium", "Hard"])[np.floor(3 * (r - 1) / len(g)).astype(int)]))
L = np.array([lev[x] for x in wp])
PUB = [("Easy", "search+pragmatics", 512, 12, .64, -2747.26), ("Easy", "no pragmatics", 512, 10, 1, -3002.81), ("Easy", "no search", 1, 8, 0, -4157.33),
       ("Medium", "search+pragmatics", 1024, 10, .64, -4742.51), ("Medium", "no pragmatics", 512, 8, 1, -4852.05), ("Medium", "no search", 1, 6, 0, -6073.74),
       ("Hard", "search+pragmatics", 256, 16, .64, -5189.06), ("Hard", "no pragmatics", 256, 10, 1, -5268.15), ("Hard", "no search", 1, 8, 0, -6822.93)]
src = [("their walker run 1", f"{out}/ours_theirwalks_fullvocab.npz"), ("their walker run 2", f"{out}2/ours_theirwalks_fullvocab.npz"),
       ("our walker, their graph", f"{out}/ours_ourwalker_fullvocab.npz"), ("our walker, our SWOW file", f"{out}/ours_ourswow_fullvocab.npz")]
rows = [dict(Level=a, model=b, budget=(c if e else None), alpha=d, beta=e, n_clues=int((L == a).sum()), published=f) for a, b, c, d, e, f in PUB]
for lab, f in src:
    q = np.load(f, allow_pickle=True); pairs = list(q["pairs"]); pidx = np.array([pairs.index(x) for x in wp]); cidx = np.array([vidx[c] for c in clue])
    for row, (lv, ty, b, a, w, _) in zip(rows, PUB):
        tot = 0.0
        for p in range(len(pairs)):
            sel = (pidx == p) & (L == lv)
            if sel.any():
                s = a * ((1 - w) * q["L0"][p] + w * q["cdf"][p][list(B).index(b)].astype(np.float64))
                tot += float((s[cidx[sel]] - (s.max() + np.log(np.exp(s - s.max()).sum()))).sum())
        row[lab] = round(tot, 2)
d = pd.DataFrame(rows)
tot = d[d.model == "search+pragmatics"].sum(numeric_only=True)
d.to_csv(f"{out}/table2_at_published_params.csv", index=False)
pd.set_option("display.width", 250); print(d.to_string(index=False))
print("search+pragmatics total:", {k: round(float(tot[k]), 2) for k in ["published"] + [s[0] for s in src]})
