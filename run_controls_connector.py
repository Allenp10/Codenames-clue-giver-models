"""No-board control on Connector (secondary dataset), 5-fold CV over the 60 word pairs.

  B-inf     sampling speaker at K -> infinity (memory prior x full listener utility)
  no-board  q(c) * exp(beta * sum_t s(c, t)): no distractors, no guesser choice
  B-1       free association only
  A         exact speaker, no memory
Same folds as run_cv.py. LL in nats per human clue; paired bootstrap over pairs.

    python run_controls_connector.py          # ~15-25 min on 4 cores
Writes results/controls_connector/{summary.csv, item_ll.csv, params.csv}
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from datasets import connector_items
from models import ExactSpeaker, SamplingSpeaker, fit
from run_cv import connector_folds
from run_team_split import NoBoard
from semantics import HERE, Lexicon

G = {}
MODELS = ["B-inf", "no-board", "A", "B-1"]


def make(name, lex):
    kw = dict(seed_mode="both", retrieval="swow", listener="L0")
    if name == "A":
        return ExactSpeaker(lex, lam=6.0, beta=2.5, omega=1.0, listener="L0"), ["lam", "beta", "omega"]
    if name == "B-1":
        return SamplingSpeaker(lex, K=1, alpha=8.0, omega=0.5, eps=0.3, **kw), ["alpha", "omega", "eps"]
    if name == "no-board":
        return NoBoard(lex, K=np.inf, beta=1.0, alpha=8.0, omega=0.5, eps=0.3, **kw), ["beta", "alpha", "omega", "eps"]
    return SamplingSpeaker(lex, K=np.inf, lam=8.0, beta=1.0, alpha=8.0, omega=0.5, eps=0.3, **kw), \
        ["lam", "beta", "alpha", "omega", "eps"]


def job(arg):
    name, f = arg
    train, test = G["folds"][f]
    t = time.time()
    m, free = make(name, G["lex"])
    nll = fit(m, train, free, maxiter=150)
    rows = []
    for it in test:
        if len(it.clue_pos):
            rows.append(dict(model=name, fold=f, pair="-".join(it.targets),
                             ll=float(it.clue_w @ m.logp(it)[it.clue_pos]), n=float(it.clue_w.sum())))
    return name, f, dict(m.p), nll, rows, time.time() - t


def main():
    out = os.path.join(HERE, "results", "controls_connector")
    os.makedirs(out, exist_ok=True)
    lex = G["lex"] = Lexicon.load(space="swow")
    items = connector_items(lex)
    G["folds"] = connector_folds(items, k=5)
    jobs = [(n, f) for f in range(5) for n in MODELS]
    rows, prm = [], []
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for name, f, p, nll, r, secs in pool.imap_unordered(job, jobs):
            rows += r; prm.append(dict(model=name, fold=f, train_nll=nll, **p))
            print(f"  {name:9s} fold {f} test LL/clue {sum(x['ll'] for x in r) / sum(x['n'] for x in r):.3f} ({secs:.0f}s)", flush=True)
    il = pd.DataFrame(rows)
    il.to_csv(os.path.join(out, "item_ll.csv"), index=False)
    pd.DataFrame(prm).sort_values(["model", "fold"]).to_csv(os.path.join(out, "params.csv"), index=False)
    ll = il.pivot(index="pair", columns="model", values="ll"); n = il.pivot(index="pair", columns="model", values="n")["B-inf"]
    rng = np.random.default_rng(0); idx = rng.integers(0, len(ll), (5000, len(ll)))
    summ = []
    for m in MODELS:
        d = (ll[m] - ll["B-inf"]).to_numpy(); nn = n.to_numpy()
        bs = d[idx].sum(1) / nn[idx].sum(1)
        summ.append(dict(model=m, ll_per_clue=ll[m].sum() / n.sum(), diff_vs_B_inf=d.sum() / nn.sum(),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n_clues=int(n.sum())))
    summ = pd.DataFrame(summ).sort_values("ll_per_clue", ascending=False)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(summ.round(3).to_string(index=False)); print("wrote", out)


if __name__ == "__main__":
    main()
