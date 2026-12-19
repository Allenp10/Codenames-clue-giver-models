"""Stage 1 screen: memory q fixed at the base B-inf fit of each fold; only the utility weights
are refitted on the training folds (convex, L-BFGS), scored on the held-out fold."""
import pickle, sys, numpy as np, pandas as pd
import os; WORK = os.environ.get("FIXES_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_work")); os.makedirs(WORK, exist_ok=True)
from scipy.optimize import minimize
D = pickle.load(open(os.path.join(WORK, "feats.pkl"), "rb"))
FF, LQ, M = D["F"], D["LQ"], D["meta"]
N = len(FF); Cmax = max(len(q) for q in LQ[0])
pos = np.array(M["pos"]); sc = pos >= 0; grp = np.array(M["grp"]); tests = M["tests"]
names = list(FF[0].keys())
def stack(nm):
    X = np.zeros((N, Cmax), np.float32)
    for i, F in enumerate(FF):
        X[i, :len(F[nm])] = F[nm]
    return X
X = {nm: stack(nm) for nm in names}
OFF = {}
for f in range(5):
    O = np.full((N, Cmax), -np.inf, np.float32)
    for i, q in enumerate(LQ[f]): O[i, :len(q)] = q
    OFF[f] = O
ar = np.arange(N)

def ll_items(off, Xs, w):
    z = off.astype(np.float64)
    for x, wi in zip(Xs, w): z = z + wi * x
    mx = z.max(1, keepdims=True); p = np.exp(z - mx); Z = p.sum(1, keepdims=True)
    lp = z - mx - np.log(Z)
    return lp, p / Z

def fit_eval(feats, f, uniform_mem=False):
    te = tests[f]; tr = ~te & sc; tei = te & sc
    off = OFF[f]
    if uniform_mem: off = np.where(np.isfinite(off), 0, -np.inf).astype(np.float32)
    Xs = [X[n] for n in feats]
    otr = off[tr]; Xtr = [x[tr] for x in Xs]; ptr = pos[tr]; a = np.arange(tr.sum())
    def nll(w):
        lp, P = ll_items(otr, Xtr, w)
        g = np.array([-(x[a, ptr].sum() - (P * x).sum()) for x in Xtr])
        return -lp[a, ptr].sum(), g
    if feats:
        r = minimize(nll, np.zeros(len(feats)), jac=True, method="L-BFGS-B")
        w = r.x
    else:
        w = np.zeros(0)
    lp, _ = ll_items(off[tei], [x[tei] for x in Xs], w)
    return w, lp[np.arange(tei.sum()), pos[tei]], np.where(tei)[0]

def run(variants):
    IL, W = {}, {}
    for name, feats in variants.items():
        ll = np.full(N, np.nan); ws = []
        for f in range(5):
            w, l, idx = fit_eval(feats, f); ll[idx] = l; ws.append(w)
        IL[name] = ll[sc]; W[name] = np.mean(ws, 0), np.std(ws, 0)
    return pd.DataFrame(IL), W

def boot(IL, ref, B=4000, seed=0):
    g = grp[sc]; ug = np.unique(g); gi = [np.where(g == u)[0] for u in ug]; rng = np.random.default_rng(seed)
    picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]
    out = {}
    for n in IL.columns:
        d = (IL[n] - IL[ref]).to_numpy(); bs = [d[ix].mean() for ix in picks]
        out[n] = (d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    return out

def table(variants, refs=("base", "nb")):
    IL, W = run(variants)
    bs = {r: boot(IL, r) for r in refs}
    rowsout = []
    for n, feats in variants.items():
        r = dict(model=n, ll=IL[n].mean())
        for ref in refs:
            d, lo, hi = bs[ref][n]; r[f"d_{ref}"] = d; r[f"ci_{ref}"] = f"[{lo:+.3f},{hi:+.3f}]"
        r["weights"] = " ".join(f"{k}={m:.2f}±{s:.2f}" for k, m, s in zip(feats, *W[n]))
        rowsout.append(r)
    return pd.DataFrame(rowsout), IL
