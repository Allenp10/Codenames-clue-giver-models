"""Embedding-only speakers, fitted by 5-fold CV on the scored clues (same folds as the final run).
P(c) = softmax over legal candidates of theta . x(c), features built only from word vectors (+ word frequency).
"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import sys, pickle, itertools
import numpy as np, pandas as pd
from scipy.optimize import minimize

tag = sys.argv[1] if len(sys.argv) > 1 else "50000_best"
P = pickle.load(open(f"prep_{tag}.pkl", "rb")); IT = P["items"]
LAMS = [5.0, 10.0, 20.0, 40.0]

def logpwin(S, n, lam):
    z = lam * S; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    if n == 1: return np.log(p[:, 0])
    tot = np.zeros(len(p))
    for o in itertools.permutations(range(n)):
        pr = np.ones(len(p)); used = np.zeros(len(p))
        for t in o:
            pr = pr * p[:, t] / np.clip(1 - used, 1e-12, None); used = used + p[:, t]
        tot += pr
    return np.log(np.clip(tot, 1e-300, None)).astype(np.float32)

def feats(setting):
    F = []
    for d in IT:
        S = d["S" + setting].astype(np.float32); n = d["n"]; T = S[:, :n]
        f = dict(mean=T.mean(1), min=T.min(1), freq=d["f" + setting])
        for lam in LAMS: f[f"pw{lam:g}"] = logpwin(S, n, lam)
        F.append(f)
    return F

MODELS = {   # name -> feature list ("pw" = log P(guesser picks all targets), lambda chosen on the training folds)
    "mean sim, no frequency": ["mean"],
    "mean sim": ["mean", "freq"],
    "min sim": ["min", "freq"],
    "mean + min sim": ["mean", "min", "freq"],
    "guesser (Model A in vector space)": ["pw", "freq"],
    "mean sim + guesser (B-inf with vector memory)": ["mean", "pw", "freq"],
    "frequency only": ["freq"],
}

def run(setting):
    F = feats(setting); pos = np.array([d["pos_" + setting] for d in IT]); fold = np.array([d["fold"] for d in IT])
    sc = np.array([d["scorable"] for d in IT])
    res = {}
    for name, fl in MODELS.items():
        lams = LAMS if "pw" in fl else [None]
        ll = np.full(len(IT), np.nan); rk = np.full(len(IT), np.nan); nc = np.array([len(F[i]["freq"]) for i in range(len(IT))])
        pars = []
        for f in range(5):
            tr = np.where(sc & (fold != f))[0]; te = np.where((fold == f) & (pos >= 0))[0]
            best = None
            for lam in lams:
                cols = [c if c != "pw" else f"pw{lam:g}" for c in fl]
                X = [np.stack([F[i][c] for c in cols], 1) for i in tr]
                def nll(th):
                    v = 0.0; g = np.zeros(len(th))
                    for x, i in zip(X, tr):
                        z = x @ th; m = z.max(); e = np.exp(z - m); s = e.sum()
                        v -= z[pos[i]] - m - np.log(s); g -= x[pos[i]] - (e @ x) / s
                    return v, g
                r = minimize(nll, np.ones(len(cols)), jac=True, method="L-BFGS-B")
                if best is None or r.fun < best[0]: best = (r.fun, r.x, lam, cols)
            _, th, lam, cols = best; pars.append(dict(fold=f, lam=lam, **dict(zip(fl, th)), train_ll=-best[0] / len(tr)))
            for i in te:
                z = np.stack([F[i][c] for c in cols], 1) @ th; lp = z - (z.max() + np.log(np.exp(z - z.max()).sum()))
                ll[i] = lp[pos[i]]; rk[i] = (lp > lp[pos[i]]).sum() + 1
        res[name] = dict(ll=ll, rank=rk, ncand=nc, pars=pd.DataFrame(pars))
        print(setting, name, "scored LL %.3f" % np.nanmean(ll[sc]), "median rank %d" % np.nanmedian(rk[sc]),
              "| excluded n=%d LL %.3f median rank %d" % ((~sc & (pos >= 0)).sum(), np.nanmean(ll[~sc]) if (~sc & (pos >= 0)).any() else np.nan,
                                                        np.nanmedian(rk[~sc]) if (~sc & (pos >= 0)).any() else -1), flush=True)
        print(res[name]["pars"].drop(columns="fold").mean().round(3).to_dict())
    return res

out = {s: run(s) for s in ("n", "w")}
pickle.dump(out, open(f"res_{tag}.pkl", "wb"))
