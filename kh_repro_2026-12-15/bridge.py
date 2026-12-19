"""Step from K&H's published setting to the K&H row of our final Connector table, one change at a
time, with K&H's own walks and embedding (speaker formula verified identical to their code).
Every row is an in-sample pooled grid fit (their grid) unless it says otherwise.
usage: python bridge.py <repo dir> <exp dir> <out dir>"""
import sys, json
import numpy as np, pandas as pd
code, exp, out = sys.argv[1:4]
A = np.array([1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32]); B = 2 ** np.arange(14)
W = np.array([0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.16, 0.20, 0.32, 0.36, 0.40, 0.5, 0.6, 0.64, 0.7, 0.8, 0.9, 1])
vocab = list(pd.read_csv(f"{exp}/model_input/vocab.csv", keep_default_na=False).Word)
vidx = {w: i for i, w in enumerate(vocab)}
low = {}
for i, w in enumerate(vocab):
    low.setdefault(w.lower(), i)
tg = pd.read_csv(f"{exp}/targets.csv", keep_default_na=False)
cl = pd.read_csv(f"{exp}/cleaned.csv", keep_default_na=False)
boards = json.load(open(f"{exp}/boards.json"))
fv = np.load(f"{out}/ours_theirwalks_fullvocab.npz", allow_pickle=True)
L0, cdf = fv["L0"], fv["cdf"].astype(np.float64)
z = np.load(f"{code}/data/lexicon_lg.npz", allow_pickle=True)
sys.path.insert(0, code); sys.dont_write_bytecode = True
from semantics import STOPWORDS
ours = {w for w, c in zip(z["words"].tolist(), z["is_candidate"]) if c and w not in STOPWORDS}
in_ours = np.array([w.lower() in ours for w in vocab])
print("their vocab words that are candidates in our lexicon:", int(in_ours.sum()), "of", len(vocab), "; our candidates:", len(ours))


def fit(keeps, clue_lists):
    """pooled grid fit; returns best LL, params, n, per-pair LL at the best point."""
    S = np.zeros((len(A), len(W), len(B))); per = np.zeros((len(A), len(W), len(B), len(tg)))
    n = 0
    for p in range(len(tg)):
        ci = np.array(clue_lists[p], dtype=int); n += len(ci)
        if not len(ci):
            continue
        k = keeps[p]
        for iw, w in enumerate(W):
            U = (1 - w) * L0[p][None, :] + w * cdf[p]
            for ia, a in enumerate(A):
                s = a * U; mx = s[:, k].max(1, keepdims=True)
                lz = mx[:, 0] + np.log(np.exp(s[:, k] - mx).sum(1))
                per[ia, iw, :, p] = (s[:, ci] - lz[:, None]).sum(1)
    S = per.sum(-1); i = np.unravel_index(np.argmax(S), S.shape)
    return float(S[i]), f"a={A[i[0]]} w={W[i[1]]} B={B[i[2]]}", n, per[i], per


allv = np.ones(len(vocab), bool)
rows, keep = [], {}
def board_mask(r):
    m = np.ones(len(vocab), bool); m[[vidx[w] for w in boards[r.boardnames] if w in vidx]] = False; return m
sub = lambda r: cl[(cl.wordpair == r.wordpair) & (cl.boardnames == r.boardnames)]
specs = [
 ("1 K&H setting: all 12,218 words, corrected clues", lambda r: allv, lambda r, k: [vidx[c] for c in sub(r).correctedClue if c in vidx]),
 ("2 board words removed from the response space", board_mask, lambda r, k: [vidx[c] for c in sub(r).correctedClue if c in vidx and k[vidx[c]]]),
 ("3 + response space cut to our lexicon's candidate words", lambda r: board_mask(r) & in_ours,
  lambda r, k: [low[c.lower()] for c in sub(r).correctedClue if c.lower() in low and k[low[c.lower()]]]),
 ("4 + raw first clues (lower-cased) instead of corrected clues", lambda r: board_mask(r) & in_ours,
  lambda r, k: [low[c.lower().strip()] for c in sub(r).Clue1 if c.lower().strip() in low and k[low[c.lower().strip()]]]),
]
last = None
for lab, kf, cf in specs:
    ks = [kf(r) for _, r in tg.iterrows()]
    cs = [cf(r, k) for (_, r), k in zip(tg.iterrows(), ks)]
    ll, par, n, pp, per = fit(ks, cs)
    rows.append(dict(step=lab, n_clues=n, mean_response_space=round(float(np.mean([k.sum() for k in ks])), 1),
                     LL=round(ll, 2), LL_per_clue=round(ll / n, 3), params=par))
    last = (pp, [len(c) for c in cs], per)
    print(rows[-1], flush=True)

# our final pipeline (held-out, 5 folds by board, our walker, our lexicon)
il = pd.read_csv(f"{code}/results/connector_final_all/item_ll.csv")
rows.append(dict(step="5 our final Connector table, K&H row (held-out 5-fold, our walks; all 60 pairs)", n_clues=int(il.n_clues.sum()),
                 mean_response_space=None, LL=round(float(il["K&H"].sum()), 2), LL_per_clue=round(float(il["K&H"].sum() / il.n_clues.sum()), 3),
                 params="a=12 w=0.7 B=512 in all 5 folds"))
print(rows[-1])
# per-pair agreement between step 4 and our final table
il["wp"] = il.pair.str.split(":").str[1]
m = pd.DataFrame(dict(wp=tg.wordpair, step4=last[0], n4=last[1])).merge(il[["wp", "n_clues", "K&H"]], on="wp", how="left")
if m["K&H"].isna().any():
    m2 = pd.DataFrame(dict(wp=tg.Word2 + "-" + tg.Word1, step4=last[0], n4=last[1])).merge(il[["wp", "n_clues", "K&H"]], on="wp")
    m = pd.concat([m.dropna(), m2])
m["d"] = m.step4 / m.n4 - m["K&H"] / m.n_clues
print("pairs matched", len(m), "same clue count", int((m.n4 == m.n_clues).sum()), "corr per-pair LL/clue",
      round(float(np.corrcoef(m.step4 / m.n4, m["K&H"] / m.n_clues)[0, 1]), 4), "mean abs diff", round(float(m.d.abs().mean()), 3))
# step 4 at exactly a=12 w=0.7 B=512
per = last[2]; v = per[list(A).index(12), list(W).index(0.7), list(B).index(512)].sum()
rows.insert(4, dict(step="4b same as 4 at a=12 w=0.7 B=512 (our final table's fitted values)", n_clues=rows[3]["n_clues"],
                    mean_response_space=rows[3]["mean_response_space"], LL=round(float(v), 2), LL_per_clue=round(float(v) / rows[3]["n_clues"], 3), params="a=12 w=0.7 B=512"))
pd.DataFrame(rows).to_csv(f"{out}/bridge_to_final_table.csv", index=False)
m.to_csv(f"{out}/bridge_per_pair.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
