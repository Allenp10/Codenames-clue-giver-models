"""Turn K&H's walks.pkl into model_output/cdfs_long.csv (the cost table pragmatics.py reads).

The public repo does not contain the script that made cdfs_long.csv; the definition used here
is the one in their blended.py (save_candidates) and experiment4.Rmd (getWalks):
  step 1 = the start word; first visit step of each word per walk;
  cdf(word, pair, B) = (# of the pair's 2000 walks whose first visit is at step <= B) / 2000,
  B in 2**arange(14).
Rows are written in vocab.csv order because pragmatics.py indexes the value vector by vocab index.

usage: python build_cdfs.py <exp dir>
"""
import sys, pickle
import numpy as np, pandas as pd

exp = sys.argv[1]
BUD = 2 ** np.arange(14)
G = pickle.load(open(f"{exp}/model_input/swow.gpickle", "rb"))
name_to_index = {v["word"]: k for k, v in G.nodes(data=True)}
rw = pickle.load(open(f"{exp}/model_input/walks.pkl", "rb"))
vocab = list(pd.read_csv(f"{exp}/model_input/vocab.csv").Word)          # same read as their code
targets = pd.read_csv(f"{exp}/targets.csv")
n = G.number_of_nodes()
vpos = np.array([name_to_index.get(w, -1) for w in vocab])
print("vocab words without a graph node:", [w for w, p in zip(vocab, vpos) if p < 0])

counts = {}
starts = rw[:, 0]
for w in sorted(set(targets.Word1) | set(targets.Word2)):
    rows = rw[starts == name_to_index[w]][:, :8192]
    assert len(rows) == 1000, (w, len(rows))
    c = np.zeros((len(BUD), n), dtype=np.int32)
    for walk in rows:
        nodes, first = np.unique(walk, return_index=True)       # first = 0-based position
        step = first + 1
        for b, B in enumerate(BUD):
            c[b, nodes[step <= B]] += 1
    counts[w] = c
np.savez_compressed(f"{exp}/model_output/kh_walk_counts.npz", words=np.array(list(counts)),
                    counts=np.stack([counts[w] for w in counts]).astype(np.uint16))

out = []
for w1, w2 in zip(targets.Word1, targets.Word2):
    cdf = (counts[w1] + counts[w2]) / 2000.0                     # (14, n_nodes)
    cv = np.where(vpos >= 0, cdf[:, np.maximum(vpos, 0)], 0.0)   # (14, |vocab|)
    for b, B in enumerate(BUD):
        out.append(pd.DataFrame({"measure": int(B), "wordpair": f"{w1}-{w2}", "Word": vocab, "value": cv[b]}))
pd.concat(out).to_csv(f"{exp}/model_output/cdfs_long.csv", index=False)
print("done", len(out))
