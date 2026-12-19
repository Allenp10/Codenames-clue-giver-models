"""Cultural Codes side check: how much does the missing 'march' embedding row cost our K&H row?

Our final Cultural Codes run (run_spec.py --final --split cv5) gives K&H its own published SWOW
embedding from data/kh_swow_embeddings.npz. That file has no row for the board word 'march'
(their file spells it 'March'), so the listener sees similarity 0.5 to it. Here the same items,
folds and grid fit are rerun twice: with the shipped rows, and with every missing lexicon word
filled from K&H's csv by a case-insensitive match. Nothing in the final pipeline is changed.

usage: python kh_cc_march.py <repo dir> <lexical-search-and-pragmatics exp dir> <out dir>
"""
import sys, os, multiprocessing as mp
import numpy as np, pandas as pd
code, exp, out = sys.argv[1:4]
sys.dont_write_bytecode = True
sys.path.insert(0, code)
import baselines_kh as kh
import run_spec as rs
from semantics import Lexicon

G = {}


def job(arg):
    v, f = arg
    items, te = G["items"], G["tests"][f]
    for it in items:
        it.kh_L0 = getattr(it, "L0_" + v)
    train = [it for it, t in zip(items, te) if not t]; test = [it for it, t in zip(items, te) if t]
    m = kh.KHSpeaker(G["lex"]); kh.fit_grid(m, train)
    return v, f, dict(m.p), [(i, float(m.logp(it)[it.clue_pos[0]])) for i, it in zip(np.where(te)[0], test) if len(it.clue_pos)]


if __name__ == "__main__":
    lex = G["lex"] = Lexicon.load(space="swow", casefold=True)
    items, rows, log = rs.build_items(lex, "drop", True)
    G["items"] = items; print(log, flush=True)
    targets = sorted(set(w for it in items for w in it.targets))
    counts, wv = kh.walk_counts(targets), kh.walk_vocab()
    shipped = kh.KHEmbeddings()
    missing = [w for w in lex.words if w not in shipped.idx]
    vocab = list(pd.read_csv(f"{exp}/model_input/vocab.csv", keep_default_na=False).Word)
    low = {}
    for i, w in enumerate(vocab):
        low.setdefault(w.lower(), i)
    E = pd.read_csv(f"{exp}/model_input/swow_embeddings.csv", keep_default_na=False).transpose().values
    add = [w for w in missing if w.lower() in low]
    z = np.load(os.path.join(code, "data", "kh_swow_embeddings.npz"))
    fixed_npz = os.path.join(out, "kh_swow_embeddings_casefixed.npz")
    np.savez(fixed_npz, words=np.array(z["words"].tolist() + add), E=np.vstack([z["E"]] + [E[low[w.lower()]][None] for w in add]))
    fixed = kh.KHEmbeddings(fixed_npz)
    bw = pd.Series([w for it in items for w in it.board])
    print("lexicon words without a row in the shipped file:", missing, "| filled:", add,
          "| turns with such a word on the board:", {w: int(sum(w in it.board for it in items)) for w in missing}, flush=True)
    # sanity: shipped rows equal K&H's csv rows
    chk = [w for w in shipped.words[:2000] if w in low]
    d = max(float(np.abs(z["E"][shipped.idx[w]] - E[low[w]]).max()) for w in chk)
    print("max |shipped row - their csv row| over", len(chk), "words:", d, flush=True)
    for v, emb in (("shipped", shipped), ("fixed", fixed)):
        for it in items:
            it.kh_L0 = None
        kh.KHSpeaker.prepare(items, lex, emb, counts, wv)
        for it in items:
            setattr(it, "L0_" + v, it.kh_L0)
    G["tests"] = rs.splits(rows, "cv5")
    res, prm = {}, []
    with mp.get_context("fork").Pool(4) as pool:
        for v, f, p, r in pool.imap_unordered(job, [(v, f) for v in ("shipped", "fixed") for f in range(5)]):
            prm.append(dict(variant=v, fold=f, **p))
            for i, ll in r:
                res[(v, i)] = ll
            print(v, f, p, flush=True)
    idx = sorted(i for v, i in res if v == "shipped")
    d = pd.DataFrame(dict(item=idx, shipped=[res[("shipped", i)] for i in idx], fixed=[res[("fixed", i)] for i in idx],
                          march_on_board=["march" in items[i].board for i in idx]))
    d.to_csv(os.path.join(out, "cc_march_items.csv"), index=False)
    pd.DataFrame(prm).sort_values(["variant", "fold"]).to_csv(os.path.join(out, "cc_march_params.csv"), index=False)
    print("N", len(d), "K&H held-out LL/clue shipped", round(d.shipped.mean(), 4), "fixed", round(d.fixed.mean(), 4),
          "diff", round((d.fixed - d.shipped).mean(), 4), "| on march boards (n=%d)" % d.march_on_board.sum(),
          round((d.fixed - d.shipped)[d.march_on_board].mean(), 4))
