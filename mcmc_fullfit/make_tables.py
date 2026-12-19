"""Collect the full-fit MCMC results into Markdown tables (reads only).

    python mcmc_fullfit/make_tables.py > results/mcmc_fullfit_2026-12-15/tables.md
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results", "mcmc_fullfit_2026-12-15")
NAME = {"Bplus": "B+", "B-inf": "B-inf"}

print("## Held-out log-likelihood per clue (95% CI: bootstrap over leakage groups)\n")
print("| Memory | Split | n | Model | Base (exact choice) | Grid version | Full fit | Full fit minus base | Grid minus base | Full fit minus grid |\n|---|---|---|---|---|---|---|---|---|---|")
ci = lambda r, c: f"{r[c]:+.3f} [{r[c + '_lo']:+.3f}, {r[c + '_hi']:+.3f}]"
for b in ("Bplus", "B-inf"):
    for s in ("cv5", "team"):
        f = os.path.join(OUT, b, s, "summary.csv")
        if os.path.exists(f):
            for _, r in pd.read_csv(f).iterrows():
                print(f"| {NAME[b]} | {'5-fold' if s == 'cv5' else 'official'} | {r.n} | {r.model} | {r.base_ll:.3f} | {r.grid_ll:.3f} | {r.full_fit_ll:.3f} | "
                      f"{ci(r, 'full_minus_base')} | {ci(r, 'grid_minus_base')} | {ci(r, 'full_minus_grid')} |")

print("\n## Fitted parameters per fold (maximum likelihood on all training turns)\n")
print("| Memory | Split | Fold | K | Training turns | Beta factor | rho | Grid's best on all training turns (beta factor, rho) | Train LL/clue: grid best | Train LL/clue: fitted | Restart moved NLL by |\n|---|---|---|---|---|---|---|---|---|---|---|")
for b in ("Bplus", "B-inf"):
    for s in ("cv5", "team"):
        f = os.path.join(OUT, b, s, "params.csv")
        if os.path.exists(f):
            for _, r in pd.read_csv(f).iterrows():
                print(f"| {NAME[b]} | {'5-fold' if s == 'cv5' else 'official'} | {r.fold} | {r.K} | {r.n_train} | {r.beta_factor:.3f} | {r.rho:.3f} | "
                      f"{r.grid_best_beta_factor}, {r.grid_best_rho} | {-r.grid_best_nll / r.n_train:.4f} | {r.train_ll_per_clue:.4f} | {r.nll_first - r.nll_restart:.3f} |")

jobs = os.path.join(OUT, "aic_bic", "jobs")
if os.path.isdir(jobs):
    T = pd.read_csv(os.path.join(HERE, "aic_bic", "results_cc", "table.csv"))
    n = float(T.n.iloc[0]); rows = []
    for m in ("B+", "B-inf", "C-16", "C-64"):
        r = T[T.model == m].iloc[0]
        rows.append(dict(model=m + (" (grid, B-inf memory)" if m.startswith("C") else ""), k=r.k, nll=r.nll, held=r.heldout_ll_per_clue, par=""))
    for fn in sorted(n for n in os.listdir(jobs) if n.endswith(".pkl")):
        r = pickle.load(open(os.path.join(jobs, fn), "rb"))
        tag = "Bplus" if r["base"].startswith("rich") else "B-inf"
        hf = os.path.join(OUT, tag, "cv5", "summary.csv")
        held = np.nan
        if os.path.exists(hf):
            h = pd.read_csv(hf); held = float(h[h.model == f"C-{r['K']}"].full_fit_ll.iloc[0])
        rows.append(dict(model=f"C-{r['K']} full fit, {NAME[tag]} memory", k=r["k"], nll=r["nll"], held=held,
                         par=f"beta factor {r['beta_factor']:.3f}, rho {r['rho']:.3f}"))
    A = pd.DataFrame(rows)
    A["AIC"] = 2 * A.nll + 2 * A.k; A["BIC"] = 2 * A.nll + A.k * np.log(n)
    bp = A[A.model == "B+"].iloc[0]
    A.to_csv(os.path.join(OUT, "aic_bic", "table.csv"), index=False)
    print(f"\n## AIC and BIC (one fit on all {n:.0f} scorable clues; k = fitted parameters only)\n")
    print("| Model | k | NLL | AIC | AIC minus B+ | BIC | BIC minus B+ | Held-out LL/clue (5-fold) | Fitted on all clues |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in A.sort_values("AIC").iterrows():
        print(f"| {r.model} | {r.k} | {r.nll:,.1f} | {r.AIC:,.1f} | {r.AIC - bp.AIC:+.1f} | {r.BIC:,.1f} | {r.BIC - bp.BIC:+.1f} | {r.held:.3f} | {r.par} |")
