"""Does local search (C) add anything once memory already has 2-step associates?
C-spread = MCMCSpeaker whose q and π come from the fitted B-spread (run_spread.py).
Same items/splits; β and ρ chosen on train over a grid; per-item test LLs and
paired bootstrap vs B-spread at the same K and at K = ∞.

    python run_spread_mcmc.py --datasets cultural_codes
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from scipy import sparse

from datasets import connector_items
from mcmc_speaker import AssocGraph, MCMCSpeaker
from paired_mcmc import boot
from run_cv import connector_folds
from run_mcmc import BETA_FAC, OUT, cc_multitarget_items
from run_spread import SpreadSpeaker
import run_spread
from semantics import Lexicon

KS = [4, 16, 32, 64]
RHOS = [0.0, 0.5, 0.8, 0.95]
BETAS = BETA_FAC[::2]
G = run_spread.G


def job(args):
    i, p = args
    it, lex, g = G["items"][i], G["lex"], G["g"]
    out = {"S_inf": float(it.clue_w @ run_spread.spread_model(p).logp(it)[it.clue_pos])}
    for bi, f in enumerate(BETAS):
        base = run_spread.spread_model(dict(p, beta=p["beta"] * f))
        res = MCMCSpeaker(lex, g, base=base).forward_multi(it, KS, RHOS)
        for rho in RHOS:
            for K in KS:
                pk = res[rho][K]
                out[f"C{K}_r{rho}_b{bi}"] = float(it.clue_w @ np.log(np.clip(pk, 1e-300, None) / pk.sum())[it.clue_pos])
        for K in KS:
            base.K = K
            out[f"S{K}_b{bi}"] = float(it.clue_w @ base.logp(it)[it.clue_pos])
    return i, out, float(it.clue_w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cultural_codes,connector")
    args = ap.parse_args()
    fits = pd.read_csv(os.path.join(OUT, "spread_fits.csv")).set_index("split")
    lex = Lexicon.load(space="swow"); g = AssocGraph(lex)
    G["lex"], G["g"] = lex, g
    G["Gmat"] = sparse.csr_matrix((g.G, g.col, g.A.indptr), shape=(g.n, g.n))
    rows = []
    for d in args.datasets.split(","):
        if d == "cultural_codes":
            its = cc_multitarget_items(lex, n_items=600); splits = [(its[:len(its) // 2], its[len(its) // 2:])]
        else:
            its = connector_items(lex); splits = connector_folds(its, k=3)
        G["items"] = its
        idx = {id(it): j for j, it in enumerate(its)}
        res = []
        for f, (tr, te) in enumerate(splits):
            r = fits.loc[f"{d}/{f}"]
            p = {k: float(r[k]) for k in ("lam", "beta", "alpha", "omega", "kappa", "eps", "g1", "g2")}
            jobs = [(idx[id(it)], p) for it in tr + te if len(it.clue_pos)]
            with mp.get_context("fork").Pool(os.cpu_count()) as pool:
                out = pool.map(job, jobs, chunksize=2)
            te_ids = {idx[id(it)] for it in te}
            L = pd.DataFrame([o for _, o, _ in out]); L["n"] = [n for *_, n in out]
            L["test"] = [i in te_ids for i, _, _ in out]
            for K in KS:
                cs = [f"S{K}_b{bi}" for bi in range(len(BETAS))]
                L[f"S{K}"] = L[cs[int(np.argmax(L.loc[~L.test, cs].sum().to_numpy()))]]
                cc = [f"C{K}_r{rho}_b{bi}" for rho in RHOS for bi in range(len(BETAS))]
                best = cc[int(np.argmax(L.loc[~L.test, cc].sum().to_numpy()))]
                L[f"C{K}"] = L[best]
                print(f"[{d}/{f}] K={K}: C-spread picks {best}", flush=True)
                for rho in RHOS:
                    cr = [f"C{K}_r{rho}_b{bi}" for bi in range(len(BETAS))]
                    L[f"C{K}_rho{rho}"] = L[cr[int(np.argmax(L.loc[~L.test, cr].sum().to_numpy()))]]
            res.append(L[L.test])
        T = pd.concat(res)
        n = T.n.to_numpy()
        for c in ["S_inf"] + [f"S{K}" for K in KS] + [f"C{K}" for K in KS] + [f"C{K}_rho{r}" for K in KS for r in RHOS]:
            rows.append(dict(dataset=d, comparison=c, mean_per_clue=T[c].sum() / n.sum()))
        for K in KS:
            for a, b in [(f"C{K}", f"S{K}"), (f"C{K}", "S_inf"), (f"C{K}_rho0.95", f"S{K}")]:
                m, lo, hi = boot((T[a] - T[b]).to_numpy(), n)
                rows.append(dict(dataset=d, comparison=f"{a} - {b}", mean_per_clue=m, ci_lo=lo, ci_hi=hi))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "spread_mcmc_summary.csv"), index=False)
        print(pd.DataFrame([r for r in rows if r["dataset"] == d]).round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
