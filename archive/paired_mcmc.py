"""Paired bootstrap (over test items / boards) of held-out log-lik differences
for the settings chosen in run_mcmc.py (reads results/mcmc_explore/fits.json)."""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from datasets import connector_items
from mcmc_speaker import AssocGraph, MCMCSpeaker
from run_cv import connector_folds
from run_mcmc import OUT, base_model, cc_multitarget_items
from semantics import Lexicon

G = {}
KS = [2, 4, 8, 16, 32, 64]


def item_lls(args):
    i, p, choice = args
    it, lex, g = G["items"][i], G["lex"], G["g"]
    out = {}
    b = base_model(lex, p)
    out["inf"] = float(it.clue_w @ b.logp(it)[it.clue_pos])
    for K in KS:
        for key in ("B", "C", "C1"):
            bf, rho = choice[f"{key}{K}"]
            bb = base_model(lex, dict(p, beta=p["beta"] * bf))
            if key == "B":
                bb.K = K
                lp = bb.logp(it)
            else:
                pk = MCMCSpeaker(lex, g, base=bb, rho=rho).forward(it, [K])[K]
                lp = np.log(np.clip(pk, 1e-300, None) / pk.sum())
            out[f"{key}{K}"] = float(it.clue_w @ lp[it.clue_pos])
    return i, out, float(it.clue_w.sum())


def boot(d, n, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (B, len(d)))
    r = d[idx].sum(1) / n[idx].sum(1)
    return float(d.sum() / n.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main():
    fits = json.load(open(os.path.join(OUT, "fits.json")))
    lex = Lexicon.load(space="swow"); G["lex"], G["g"] = lex, AssocGraph(lex)
    rows = []
    for d in ("cultural_codes", "connector"):
        if d == "cultural_codes":
            its = cc_multitarget_items(lex, n_items=600)
            splits = [(its[:len(its) // 2], its[len(its) // 2:])]
        else:
            its = connector_items(lex); splits = connector_folds(its, k=3)
        G["items"] = its
        idx = {id(it): j for j, it in enumerate(its)}
        res = []
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            for f, (_, te) in enumerate(splits):
                fz = fits[f"{d}/{f}"]
                jobs = [(idx[id(it)], fz["p"], fz["choice"]) for it in te if len(it.clue_pos)]
                res += pool.map(item_lls, jobs)
        L = pd.DataFrame([r for _, r, _ in res]); n = np.array([x for *_, x in res])
        for K in KS:
            for a, b_ in (("C", "B"), ("C1", "B"), (f"C", "inf"), ("B", "inf")):
                ka = f"{a}{K}"; kb = b_ if b_ == "inf" else f"{b_}{K}"
                m, lo, hi = boot((L[ka] - L[kb]).to_numpy(), n)
                rows.append(dict(dataset=d, K=K, diff=f"{ka} - {kb}", mean_per_clue=m, ci_lo=lo, ci_hi=hi,
                                 n_units=len(n)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "paired_bootstrap.csv"), index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
