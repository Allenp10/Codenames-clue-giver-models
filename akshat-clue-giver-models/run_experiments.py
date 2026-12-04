"""Fit Model A (exact) and Model B (sampling, K = 1 ... ∞) to human clues and
run the three diagnostic analyses described in the PDF.

    python run_experiments.py                    # Connector + Cultural Codes
    python run_experiments.py --dataset connector --quick

Writes results/*.csv, results/*.png and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from datasets import connector_items, cultural_codes_items
from models import ExactSpeaker, SamplingSpeaker, evaluate, fit, utility
from semantics import HERE, Lexicon

OUT = os.path.join(HERE, "results")
K_GRID = [1, 2, 4, 8, 16, 32, 64, 128, np.inf]


def spearman(x, y):
    rx = pd.Series(x).rank().to_numpy(); ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


_JOB = None


def _fit_B(K):
    lex, items, start, kfree, maxiter, lamfree = _JOB
    B = SamplingSpeaker(lex, K=K, alpha=10.0, **start)
    free = ("alpha", "omega") if K == 1 else lamfree + ("beta", "alpha", "omega") + kfree
    fit(B, items, free, maxiter=maxiter)
    # K is a fitted (discrete) parameter too, except at the K=1 / K=inf ends
    return dict(B.p), evaluate(B, items), len(free) + int(K != 1 and np.isfinite(K))


def fit_all(lex, items, use_kappa, k_grid, maxiter, fix_lam=None):
    rows, models = [], {}
    kfree = ("kappa",) if use_kappa else ()
    t = time.time()
    lamfree = () if fix_lam else ("lam",)
    A = ExactSpeaker(lex, lam=fix_lam or 10, beta=5, omega=0.3, kappa=1.0 if use_kappa else 0.0)
    fit(A, items, lamfree + ("beta", "omega") + kfree, maxiter=maxiter)
    ev = evaluate(A, items)
    rows.append(dict(model="A exact", K=np.nan, n_params=2 + len(lamfree) + len(kfree), **A.p, **ev))
    models["A"] = A
    print(f"  A exact: LL/clue={ev['ll_per_clue']:.3f} top5={ev['top5']:.3f}  ({time.time()-t:.0f}s)")
    start = dict(lam=A.p["lam"], beta=A.p["beta"], omega=A.p["omega"], kappa=A.p["kappa"])
    global _JOB
    _JOB = (lex, items, start, kfree, maxiter, lamfree)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(len(k_grid), os.cpu_count() or 1)) as pool:
        results = pool.map(_fit_B, k_grid)
    for K, (p, ev, n_par) in zip(k_grid, results):
        B = SamplingSpeaker(lex, K=K, **p)
        rows.append(dict(model="B sampling", K=K, n_params=n_par, **p, **ev))
        models[K] = B
        print(f"  B K={K}: LL/clue={ev['ll_per_clue']:.3f} top5={ev['top5']:.3f}")
    df = pd.DataFrame(rows)
    df["AIC"] = 2 * df.nll + 2 * df.n_params
    return df, models


def asymmetry_analysis(lex, items, models, rng, n_sim=200):
    """Prediction 1: a sampler that retrieves from ONE target at a time gives
    lopsided clues (close to one target, far from the other) -- more lopsided
    than an exact speaker. Measure |sim(c,t1) - sim(c,t2)| for human clues
    vs. each model's predictive distribution."""
    out = []
    for it in items:
        if len(it.targets) != 2 or not len(it.clue_pos):
            continue
        asym = np.abs(it.S[:, 0] - it.S[:, 1])
        h = float(np.average(asym[it.clue_pos], weights=it.clue_w))
        row = dict(pair=" - ".join(it.targets), human=h, level=it.meta.get("level"))
        for name, m in models.items():
            row[name] = float(np.dot(np.exp(m.logp(it)), asym))
        out.append(row)
    return pd.DataFrame(out)


def assassin_analysis(lex, items, models):
    """Prediction 2: board-blind retrieval => clues closer to the assassin than
    an exact speaker would give. Measure max_a sim(c, a)."""
    out = []
    for it in items:
        if not it.assassins or not len(it.clue_pos):
            continue
        n = len(it.targets)
        d = it.S[:, n:n + len(it.assassins)].max(axis=1)
        row = dict(human=float(np.average(d[it.clue_pos], weights=it.clue_w)),
                   n_targets=n)
        for name, m in models.items():
            row[name] = float(np.dot(np.exp(m.logp(it)), d))
        out.append(row)
    return pd.DataFrame(out)


def rt_analysis(items, A, B):
    """Prediction 3: a satisficing sampler needs more draws for hard pairs, so
    E[#samples] should track clue RT. The exact model has no process to time;
    as a fair competitor we use its best achievable utility max_c U(c)."""
    rows = []
    for it in items:
        Ub = utility(it, B.p["lam"], B.p["kappa"])
        rows.append(dict(pair=" - ".join(it.targets), level=it.meta["level"],
                         rt=it.meta["median_rt"], Umax_A=float(utility(it, A.p["lam"]).max()),
                         Ub=Ub))
    df = pd.DataFrame(rows)
    # one global threshold: the median over items of each item's 99th-pct utility
    theta = float(np.median([np.quantile(u, 0.99) for u in df.Ub]))
    df["E_samples_B"] = [B.expected_search_length(it, theta) for it in items]
    df = df.drop(columns="Ub")
    return df, theta


def plot(fit_df, asym, ass, rt, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, blue, orange, grey = "#222222", "#2a6fdb", "#e07b00", "#888888"
    nfig = 2 + (asym is not None and len(asym) > 0) + (ass is not None and len(ass) > 0) \
        + (rt is not None)
    ncol = (nfig + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(4.6 * ncol, 7.0))
    axes = axes.ravel()
    ax = axes[0]
    b = fit_df[fit_df.model == "B sampling"]
    xs = [str(int(k)) if np.isfinite(k) else "∞" for k in b.K]
    ax.plot(xs, b.ll_per_clue, "o-", color=blue, label="B: sampling (K draws)")
    a = fit_df[fit_df.model == "A exact"].ll_per_clue.iloc[0]
    ax.axhline(a, color=orange, ls="--", label="A: exact")
    ax.set_xlabel("K (candidates retrieved)"); ax.set_ylabel("log-lik per human clue")
    ax.set_title(f"{name}: fit vs. search budget", fontsize=10); ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    ax.plot(xs, b.top5, "o-", color=blue)
    ax.axhline(fit_df[fit_df.model == "A exact"].top5.iloc[0], color=orange, ls="--")
    ax.set_xlabel("K"); ax.set_ylabel("P(human clue in model top-5)")
    ax.set_title("top-5 accuracy", fontsize=10)
    i = 2
    if asym is not None and len(asym):
        ax = axes[i]; i += 1
        cols = ["human", "A", "B_best", "B_K1"]
        vals = [asym[c].mean() for c in cols]
        ax.bar(["human", "A exact", "B best K", "B K=1"], vals, color=[ink, orange, blue, grey])
        ax.set_ylabel("|sim(c,t1) − sim(c,t2)|"); ax.set_title("clue lopsidedness", fontsize=10)
    if ass is not None and len(ass):
        ax = axes[i]; i += 1
        cols = ["human", "A", "B_best", "B_K1"]
        ax.bar(["human", "A exact", "B best K", "B K=1"], [ass[c].mean() for c in cols],
               color=[ink, orange, blue, grey])
        ax.set_ylabel("max sim(clue, assassin)"); ax.set_title("assassin proximity", fontsize=10)
    if rt is not None:
        ax = axes[i]
        ax.scatter(np.log(rt.E_samples_B), rt.rt, s=14, color=blue)
        ax.set_xlabel("log E[#samples] (Model B)"); ax.set_ylabel("median clue RT (s)")
        ax.set_title(f"RT: Spearman ρ={spearman(rt.E_samples_B, rt.rt):.2f}", fontsize=10)
    for ax in axes[nfig:]:
        ax.set_visible(False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(OUT, f"{name.lower().replace(' ', '_')}_summary.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run(dataset, lex, quick=False, n_cc=400):
    rng = np.random.default_rng(0)
    k_grid = [1, 4, 16, np.inf] if quick else K_GRID
    maxiter = 120 if quick else 300
    if dataset == "connector":
        items = connector_items(lex)
        use_kappa = False
        fix_lam = None
    else:
        items = cultural_codes_items(lex, n_items=n_cc)
        use_kappa = True
        # With 1 target and no fixed guesser sharpness, λ drifts to 0 and κ becomes
        # unidentifiable (L0 flat => assassin term constant). Fix λ at the
        # Connector estimate (or, better, fit it on guess data; see PDF §2).
        conn = os.path.join(OUT, "connector_fits.csv")
        fix_lam = float(pd.read_csv(conn).lam.iloc[0]) if os.path.exists(conn) else 5.0
        print(f"  λ fixed at {fix_lam:.2f}")
    n_h = sum(it.clue_w.sum() for it in items); n_oov = sum(it.n_oov for it in items)
    print(f"[{dataset}] {len(items)} items, {int(n_h)} scorable clues "
          f"({n_oov} clues outside the lexicon dropped)")
    fit_df, models = fit_all(lex, items, use_kappa, k_grid, maxiter, fix_lam)
    b = fit_df[fit_df.model == "B sampling"]
    best_k = b.loc[b.ll_per_clue.idxmax(), "K"]
    print(f"  best K = {best_k}")
    sel = {"A": models["A"], "B_best": models[best_k], "B_K1": models[1]}
    asym = asymmetry_analysis(lex, items, sel, rng)
    ass = assassin_analysis(lex, items, sel)
    rt = theta = None
    if dataset == "connector":
        rt, theta = rt_analysis(items, models["A"], models[best_k] if best_k != 1 else models[4])
    fit_df.to_csv(os.path.join(OUT, f"{dataset}_fits.csv"), index=False)
    summary = dict(dataset=dataset, items=len(items), clues=int(n_h), oov=int(n_oov),
                   best_K=float(best_k))
    if len(asym):
        asym.to_csv(os.path.join(OUT, f"{dataset}_asymmetry.csv"), index=False)
        summary["asymmetry_means"] = asym[["human", "A", "B_best", "B_K1"]].mean().round(4).to_dict()
    if len(ass):
        ass.to_csv(os.path.join(OUT, f"{dataset}_assassin.csv"), index=False)
        summary["assassin_means"] = ass[["human", "A", "B_best", "B_K1"]].mean().round(4).to_dict()
    if rt is not None:
        rt.to_csv(os.path.join(OUT, f"{dataset}_rt.csv"), index=False)
        summary["rt"] = dict(theta=theta,
                             spearman_B_samples=spearman(rt.E_samples_B, rt.rt),
                             spearman_A_negUmax=spearman(-rt.Umax_A, rt.rt),
                             median_rt_by_level=rt.groupby("level").rt.median().to_dict())
    summary["figure"] = plot(fit_df, asym, ass, rt, "Connector" if dataset == "connector" else "Cultural Codes")
    print(json.dumps(summary, indent=1, default=float))
    with open(os.path.join(OUT, f"{dataset}_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    return fit_df, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["connector", "cultural_codes", "both"], default="both")
    ap.add_argument("--quick", action="store_true", help="coarse K grid, fewer optimiser steps")
    ap.add_argument("--n_cc", type=int, default=400, help="Cultural Codes items to fit")
    ap.add_argument("--replot", action="store_true", help="redraw figures from results/*.csv")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.replot:
        for d, nm in (("connector", "Connector"), ("cultural_codes", "Cultural Codes")):
            rd = lambda f: pd.read_csv(os.path.join(OUT, f"{d}_{f}.csv")) \
                if os.path.exists(os.path.join(OUT, f"{d}_{f}.csv")) else None
            print(plot(rd("fits"), rd("asymmetry"), rd("assassin"), rd("rt"), nm))
        raise SystemExit
    lex = Lexicon.load()
    print(f"lexicon: {len(lex.cand)} candidate clue words; "
          f"retrieval = {'SWOW' if lex.W is not None else 'embedding fallback'}")
    for d in (["connector", "cultural_codes"] if args.dataset == "both" else [args.dataset]):
        run(d, lex, quick=args.quick, n_cc=args.n_cc)
