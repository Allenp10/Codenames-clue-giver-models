"""Can the search budget K and the choice temperature β be told apart?

1. Likelihood surface over (K, β) on the real Connector clues, all other
   parameters fixed at the full-data fit of B-one-L0 (SWOW space).
2. Parameter recovery: simulate data sets (same boards, same number of clues
   as the humans) from known (K, β), refit β and α for every K on the grid,
   and record which (K, β) comes back.
3. Model recovery: simulate from Model A and from Model B (K=4), fit both.

    python identifiability.py          # ~25 min on 4 cores
"""
import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from datasets import connector_items
from models import ExactSpeaker, SamplingSpeaker, Item, fit, neg_loglik
from semantics import HERE, Lexicon

OUT = os.path.join(HERE, "results")
KS = [1, 2, 4, 8, 16, 32, 64, np.inf]
G = {}


def simulate(model, items, rng):
    out = []
    for it in items:
        n = int(it.clue_w.sum())
        lp = model.logp(it)
        pos, cnt = np.unique(rng.choice(len(lp), n, p=np.exp(lp)), return_counts=True)
        new = Item(targets=it.targets, bystanders=it.bystanders, assassins=it.assassins, meta=it.meta)
        new.cand, new.S, new.S_vec, new.Wq = it.cand, it.S, it.S_vec, it.Wq
        new.clue_pos, new.clue_w = pos, cnt.astype(float)
        out.append(new)
    return out


def fit_K(args):
    """Refit β, α at one K on one simulated data set."""
    key, K = args
    data, p = G["sims"][key], G["p"]
    m = SamplingSpeaker(G["lex"], K=K, **p, seed=11)
    nll = fit(m, data, ("alpha", "omega", "eps") if K == 1 else ("beta", "alpha"), maxiter=80)
    return key, K, nll, m.p["beta"]


def fit_A(key):
    data, p = G["sims"][key], G["pA"]
    m = ExactSpeaker(G["lex"], **p)
    return key, fit(m, data, ("lam", "beta", "omega"), maxiter=120)


def main():
    lex = Lexicon.load(space="swow")
    items = [it for it in connector_items(lex) if len(it.clue_pos)]
    G["lex"] = lex
    # full-data fits that define the "true" parameters
    B = SamplingSpeaker(lex, K=16, lam=8, beta=1, alpha=8, omega=0.5, eps=0.3)
    fit(B, items, ("lam", "beta", "alpha", "omega", "eps"), maxiter=200)
    A = ExactSpeaker(lex, lam=6, beta=2.5, omega=1)
    fit(A, items, ("lam", "beta", "omega"), maxiter=150)
    p = {k: v for k, v in B.p.items()}
    G["p"], G["pA"] = p, dict(A.p)
    print("B fit:", {k: round(v, 3) for k, v in p.items()})

    # 1. surface over (K, β)
    betas = p["beta"] * np.array([0.25, 0.5, 1, 2, 4])
    surf = []
    for K in KS:
        for b in betas:
            m = SamplingSpeaker(lex, K=K, **{**p, "beta": b}, seed=3)
            surf.append(dict(K=K, beta=b, nll=neg_loglik(m, items)))
    surf = pd.DataFrame(surf)
    surf.to_csv(os.path.join(OUT, "ident_surface.csv"), index=False)

    # 2. + 3. simulated data sets
    rng = np.random.default_rng(5)
    sims, truth = {}, {}
    for Kt in (4, 32):
        for bf in (0.5, 2.0):
            for rep in range(2):
                key = f"K{Kt}_b{bf}_r{rep}"
                gen = SamplingSpeaker(lex, K=Kt, **{**p, "beta": p["beta"] * bf}, seed=100 + rep)
                sims[key] = simulate(gen, items, rng)
                truth[key] = (Kt, p["beta"] * bf)
    for rep in range(2):
        sims[f"A_r{rep}"] = simulate(A, items, rng)
        truth[f"A_r{rep}"] = ("A", A.p["beta"])
    G["sims"] = sims
    jobs = [(k, K) for k in sims for K in KS]
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        res = pool.map(fit_K, jobs)
        resA = dict(pool.map(fit_A, list(sims)))
    rec = []
    for key in sims:
        r = sorted([x for x in res if x[0] == key], key=lambda x: x[2])
        best = r[0]
        rec.append(dict(data=key, true_K=truth[key][0], true_beta=truth[key][1],
                        best_K=best[1], beta_hat=best[3], nll_B_best=best[2],
                        nll_A=resA[key], A_minus_B=resA[key] - best[2],
                        **{f"nll_K{x[1]}": x[2] for x in r}))
    rec = pd.DataFrame(rec)
    rec.to_csv(os.path.join(OUT, "ident_recovery.csv"), index=False)
    print(rec[["data", "true_K", "true_beta", "best_K", "beta_hat", "A_minus_B"]].round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    Z = surf.pivot(index="beta", columns="K", values="nll")
    Z = Z - Z.values.min()
    im = ax.imshow(np.log10(1 + Z.values), aspect="auto", cmap="viridis_r", origin="lower")
    ax.set_xticks(range(len(Z.columns)), [str(int(k)) if np.isfinite(k) else "∞" for k in Z.columns])
    ax.set_yticks(range(len(Z.index)), [f"{b:.2f}" for b in Z.index])
    ax.set_xlabel("K"); ax.set_ylabel("β")
    ax.set_title("Connector: log10(1 + ΔNLL) over (K, β)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ident_surface.png"), dpi=160)
    json.dump(dict(B_fit=p, A_fit=dict(A.p)), open(os.path.join(OUT, "ident_fits.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
