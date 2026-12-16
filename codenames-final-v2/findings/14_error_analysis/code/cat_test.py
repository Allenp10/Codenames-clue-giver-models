import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import pickle
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from nltk.corpus import wordnet as wn
from semantics import Lexicon, DATA
import run_spec, explore_memory as em
lex = em.G["lex"] = Lexicon.load(space="swow", casefold=True)
items, rows, log = run_spec.build_items(lex, "drop", True); em.add_memory_rows(items, lex)
tests = run_spec.splits(rows, "cv5"); J = os.path.join(ROOT, "results", "spec_cv5_final", "jobs") + os.sep
widx = lex.idx
def closure_ids(t, mind):
    out = set()
    for s in wn.synsets(t, "n"):
        for p in s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()):
            if p.min_depth() >= mind:
                out |= {widx[l.lower()] for l in p.lemma_names() if l.lower() in widx}
    return out
feats = {}
for mind in (1, 4):
    C = {}
    F = []
    for it in items:
        h = np.zeros(len(it.cand)); pos = {c: k for k, c in enumerate(it.cand)}
        for t in it.targets:
            if t not in C: C[t] = closure_ids(t, mind)
            for c in C[t]:
                if c in pos: h[pos[c]] += 1
        F.append(h)
    feats[f"hyper_depth>={mind}_count"] = F
    feats[f"hyper_depth>={mind}_all"] = [(h == len(it.targets)).astype(float) for h, it in zip(F, items)]
LP = [None] * len(items)
for f, te in enumerate(tests):
    p = pickle.load(open(J + f"rich:back+two_{f}.pkl", "rb"))
    m, _ = em.make_rich("back+two", lex); m.p.update({k: float(v) for k, v in p[2].items() if k in m.p})
    LP[f] = [m.logp(it) if len(it.clue_pos) else None for it in items]      # every item under fold f's params
sc = np.array([len(it.clue_pos) > 0 for it in items])
grp = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index").leakage_group.reindex(rows[sc]).to_numpy()
ug = np.unique(grp); gi = [np.where(grp == u)[0] for u in ug]; rng = np.random.default_rng(0)
picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(4000)]
def ll(i, f, F, g):
    s = LP[f][i] + g * F[i]; s = s - s.max(); c = items[i].clue_pos[0]
    return s[c] - np.log(np.exp(s).sum())
for name, F in feats.items():
    gain = np.full(len(items), np.nan); gs = []
    for f, te in enumerate(tests):
        tr = np.where(~te & sc)[0]; ts = np.where(te & sc)[0]
        r = minimize_scalar(lambda g: -sum(ll(i, f, F, g) for i in tr), bounds=(-5, 10), method="bounded"); gs.append(r.x)
        for i in ts: gain[i] = ll(i, f, F, r.x) - ll(i, f, F, 0.0)
    d = gain[sc]; bs = [d[ix].mean() for ix in picks]
    used = np.mean([F[i][items[i].clue_pos[0]] > 0 for i in np.where(sc)[0]])
    print(f"{name}: gamma {np.round(gs,2)}  held-out gain {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]  human clues with feature>0: {used:.3f}")
pickle.dump((feats["hyper_depth>=1_count"], rows), open("h1.pkl", "wb"))
