"""Run our port (baselines_kh.py at the repository root, imported unmodified) in K&H's own
Experiment 1 setup: their boards, their 2,148 in-vocabulary corrected clues, their vocabulary,
their SWOW embedding, their parameter grid, and their response space (softmax over the clue
tokens people gave for that pair).

Three versions of the walk term:
  theirwalks : our speaker fed the first-visit counts of THEIR graph-walker run
  ourwalker  : our SwowWalker run on THEIR graph file (swow_strengths.csv)
  ourswow    : our SwowWalker run on OUR SWOW-EN18 R123 file (what the final pipeline uses)

usage: python ours_identical.py <repo dir> <exp dir> <out dir> <variant>
"""
import sys, os, json, types, csv
import numpy as np, pandas as pd
code, exp, out, variant = sys.argv[1:5]
sys.dont_write_bytecode = True
sys.path.insert(0, code)
import baselines_kh as kh

vocab = list(pd.read_csv(f"{exp}/model_input/vocab.csv", keep_default_na=False).Word)
vidx = {w: i for i, w in enumerate(vocab)}
targets = pd.read_csv(f"{exp}/targets.csv", keep_default_na=False)
clues = pd.read_csv(f"{exp}/cleaned.csv", keep_default_na=False)
boards = json.load(open(f"{exp}/boards.json"))

# ---- their embedding, in our container format
npz = f"{out}/their_swow_embeddings.npz"
if not os.path.exists(npz):
    E = pd.read_csv(f"{exp}/model_input/swow_embeddings.csv", keep_default_na=False).transpose().values
    assert E.shape == (len(vocab), 300)
    np.savez(npz, words=np.array(vocab), E=E.astype(np.float64))
emb = kh.KHEmbeddings(npz)

# ---- walk counts
tw = sorted(set(targets.Word1) | set(targets.Word2))
if variant == "theirwalks":
    z = np.load(f"{exp}/model_output/kh_walk_counts.npz", allow_pickle=True)
    import pickle
    G = pickle.load(open(f"{exp}/model_input/swow.gpickle", "rb"))
    walk_words = [G.nodes[k]["word"] for k in range(G.number_of_nodes())]
    walk_words = [w if isinstance(w, str) else "nan" for w in walk_words]
    counts = {w: c for w, c in zip(z["words"].tolist(), z["counts"])}
else:
    if variant == "ourwalker":
        tab = f"{out}/their_swow_strengths.tsv"
        if not os.path.exists(tab):
            pd.read_csv(f"{exp}/model_input/swow_strengths.csv", keep_default_na=False) \
              .to_csv(tab, sep="\t", index=False, quoting=csv.QUOTE_NONE)
        walker = kh.SwowWalker(tab)
    else:
        walker = kh.SwowWalker()                       # project SWOW-EN18 R123 file
    kh.CACHE = f"{out}/cache_{variant}"
    counts = kh.walk_counts(tw, walker=walker)
    walk_words = walker.words
    print("targets without walks:", [w for w in tw if w not in counts])

# ---- items: one per target pair; candidates = the human clue tokens (their `clueset`)
lex = types.SimpleNamespace(words=vocab)
items, meta = [], []
for _, r in targets.iterrows():
    cl = clues[(clues.wordpair == r.wordpair) & (clues.boardnames == r.boardnames)]
    tok = [c for c in cl.correctedClue if c in vidx]
    board = [r.Word1, r.Word2] + [w for w in boards[r.boardnames] if w not in (r.Word1, r.Word2)]
    it = types.SimpleNamespace(cand=np.array([vidx[c] for c in tok]), board=board, targets=[r.Word1, r.Word2],
                               clue_pos=np.arange(len(tok)), clue_w=np.ones(len(tok)), kh_L0=None)
    items.append(it)
    meta += [(r.wordpair, c) for c in tok]
kh.KHSpeaker.prepare(items, lex, emb, counts, walk_words)

# ---- full-vocabulary pieces too (for the response-space comparison)
full = []
for _, r in targets.iterrows():
    board = [r.Word1, r.Word2] + [w for w in boards[r.boardnames] if w not in (r.Word1, r.Word2)]
    full.append(types.SimpleNamespace(cand=np.arange(len(vocab)), board=board, targets=[r.Word1, r.Word2], kh_L0=None))
kh.KHSpeaker.prepare(full, lex, emb, counts, walk_words)
np.savez_compressed(f"{out}/ours_{variant}_fullvocab.npz", L0=np.stack([f.kh_L0 for f in full]),
                    cdf=np.stack([f.kh_cdf for f in full]).astype(np.float32), pairs=np.array(targets.wordpair))

# ---- log-probabilities on their grid
m = kh.KHSpeaker(lex)
A, W, B = kh.ALPHA_GRID, kh.W_GRID, kh.BUDGETS
lp = np.zeros((len(A), len(W), len(B), len(meta)))
for ia, a in enumerate(A):
    for iw, w in enumerate(W):
        for ib, b in enumerate(B):
            m.p.update(alpha=a, w=w, budget=int(b), lapse=0.0)
            lp[ia, iw, ib] = np.concatenate([m.logp(it) for it in items])
np.savez_compressed(f"{out}/ours_{variant}_logp.npz", logp=lp, alpha=np.array(A), w=np.array(W), budget=B,
                    wordpair=np.array([x[0] for x in meta]), clue=np.array([x[1] for x in meta]))
print("done", variant, lp.shape)
