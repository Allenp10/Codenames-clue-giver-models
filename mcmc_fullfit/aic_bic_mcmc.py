"""AIC / BIC for the fully fitted MCMC speaker (C-16, C-64), same method as aic_bic/run_aic_bic.py.

The base model's all-data fit (all 568 scorable clues, final configuration) is read from
aic_bic/results_cc/jobs/fit_<base>.pkl. Given that fit, the two parameters the chain owns
(beta factor, rho) are fitted by maximum likelihood on all 568 clues: Nelder-Mead, then
restarts from the optimum until the NLL moves by less than 0.01.
    AIC = 2 NLL + 2 k        BIC = 2 NLL + k ln n       k = base model's free parameters + 2
The fit is two-stage (memory and utility parameters stay at the base model's optimum), so the
NLL is an upper bound on what a joint fit of all k parameters would reach.

    python mcmc_fullfit/aic_bic_mcmc.py
Writes results/mcmc_fullfit_2026-12-15/aic_bic/{table.csv, insample_items.csv, jobs/}. Resumable.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mcmc_fullfit as ff                                # noqa: E402
from run_mcmc_fullfit import G, HERE, em, AssocGraph, Lexicon, SamplingSpeaker, build_items   # noqa: E402

OUT = os.path.join(HERE, "results", "mcmc_fullfit_2026-12-15", "aic_bic")
AB = os.path.join(HERE, "aic_bic", "results_cc")
START = {16: (1.1, 0.5), 64: (1.1, 0.9)}                    # near the fold-wise optima of the CV run
TAG = {"rich:back+two": "C+", "B-inf": "C"}


def job(arg):
    base, K = arg
    path = os.path.join(OUT, "jobs", f"{TAG[base]}-{K}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from scipy.optimize import minimize
    G["base"] = base
    fitb = pickle.load(open(os.path.join(AB, "jobs", f"fit_{base.replace(':', '_')}.pkl"), "rb"))
    p = {k: v for k, v in fitb["p"].items() if np.isscalar(v)}
    sc = [it for it in G["items"] if len(it.clue_pos)]
    t0 = time.time(); hist = []
    memo = ff.Memo(path.replace(".pkl", ".evals"))

    def f_x(x):
        bf, rho = float(np.exp(x[0])), float(np.clip(x[1], 0.0, 1.0))
        v = memo.get((bf, rho), lambda: -float(sum(ff.item_scores(it, p, bf, [rho], [K])[0][0, 0] for it in sc)))
        hist.append((bf, rho, v)); return v

    x = np.array([np.log(START[K][0]), START[K][1]]); trace = []
    for r, (mf, db, dr) in enumerate([(26, 0.25, 0.15), (10, 0.1, 0.08), (10, 0.06, 0.05), (10, 0.04, 0.03), (10, 0.03, 0.02)]):
        s = -dr if x[1] > 0.5 else dr
        res = minimize(f_x, x, method="Nelder-Mead",
                       options=dict(maxfev=mf, xatol=1e-2, fatol=1e-3, initial_simplex=np.vstack([x, x + [db, 0], x + [0, s]])))
        x = np.array([res.x[0], np.clip(res.x[1], 0.0, 1.0)]); trace.append(float(res.fun))
        if len(trace) > 1 and trace[-2] - trace[-1] < 0.01:
            break
    bf, rho = float(np.exp(x[0])), float(x[1])
    S = [ff.item_scores(it, p, bf, [rho], [K]) for it in sc]
    out = dict(base=base, K=K, beta_factor=bf, rho=rho, trace=trace, nll=-float(sum(s[0][0, 0] for s in S)),
               k=len(fitb["free"]) + 2, base_free=fitb["free"], base_nll=float(fitb["trace"][-1]),
               ll=np.array([s[0][0, 0] for s in S]), top5=np.array([s[1][0, 0] for s in S]),
               hist=hist, secs=time.time() - t0)
    pickle.dump(out, open(path, "wb"))
    return out


def main():
    os.makedirs(os.path.join(OUT, "jobs"), exist_ok=True)
    bases = sys.argv[1].split(",") if len(sys.argv) > 1 else list(TAG)
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    SamplingSpeaker.fallback = "swow"
    lex = G["lex"] = Lexicon.load(space="swow", casefold=True)
    items, rows, log = build_items(lex, "drop", full_board=True)
    em.add_memory_rows(items, lex)
    G["items"], G["g"] = items, AssocGraph(lex)
    jobs = [(b, K) for b in bases for K in (64, 16)]
    with mp.get_context("fork").Pool(min(procs, len(jobs))) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(f"  {TAG[r['base']]}-{r['K']}: beta factor {r['beta_factor']:.3f} rho {r['rho']:.3f} NLL {r['nll']:.3f} "
                  f"(base {r['base_nll']:.3f}) trace {np.round(r['trace'], 3).tolist()} ({r['secs']:.0f}s, {len(r['hist'])} evals)", flush=True)


if __name__ == "__main__":
    main()
