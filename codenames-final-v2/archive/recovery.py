"""Can K be recovered? Simulate clues from Model B with a known K on the real
Connector boards (same number of clues per item as the humans gave), then
score the simulated data under every K on the grid (re-fitting β only, other
parameters at their generating values). If the best-scoring K tracks the true
K, the search budget is identifiable at this sample size.

    python recovery.py
"""
import os

import numpy as np
import pandas as pd

from datasets import connector_items
from models import SamplingSpeaker, evaluate, fit
from semantics import HERE, Lexicon

OUT = os.path.join(HERE, "results")


def main(true_ks=(2, 8, 32, np.inf), grid=(1, 2, 4, 8, 16, 32, 64, np.inf), reps=2):
    lex = Lexicon.load()
    items = connector_items(lex)
    fits = pd.read_csv(os.path.join(OUT, "connector_fits.csv"))
    b = fits[(fits.model == "B sampling") & np.isinf(fits.K)].iloc[0]
    p = {k: float(b[k]) for k in ("lam", "beta", "alpha", "omega", "kappa")}
    rng = np.random.default_rng(1)
    rows = []
    for rep in range(reps):
        for Kt in true_ks:
            gen = SamplingSpeaker(lex, K=Kt, **p, seed=100 + rep)
            sim_items = []
            for it in items:
                n = int(it.clue_w.sum())
                if n == 0:
                    continue
                lp = gen.logp(it)
                draws = rng.choice(len(lp), n, p=np.exp(lp))
                pos, cnt = np.unique(draws, return_counts=True)
                new = type(it)(targets=it.targets, bystanders=it.bystanders,
                               assassins=it.assassins, meta=it.meta)
                new.cand, new.S = it.cand, it.S
                new.clue_pos, new.clue_w, new.n_oov = pos, cnt.astype(float), 0
                sim_items.append(new)
            lls = {}
            for Kf in grid:
                m = SamplingSpeaker(lex, K=Kf, **p, seed=7)
                if Kf != 1:
                    fit(m, sim_items, ("beta",), maxiter=60)
                lls[Kf] = evaluate(m, sim_items)["ll_per_clue"]
            best = max(lls, key=lls.get)
            rows.append(dict(rep=rep, true_K=Kt, best_K=best,
                             **{f"LL_K{k}": v for k, v in lls.items()}))
            print(f"rep {rep} true K={Kt}: best K={best}  ",
                  {k: round(v, 3) for k, v in lls.items()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "recovery_K.csv"), index=False)
    return df


if __name__ == "__main__":
    main()
