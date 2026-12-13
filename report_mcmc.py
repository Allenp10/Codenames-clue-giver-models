"""Plots + summary for results/mcmc_explore (run after run_mcmc.py)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_mcmc import OUT


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = pd.read_csv(os.path.join(OUT, "heldout_summary.csv"))
    ds = list(s.dataset.unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(6.2 * len(ds), 4.3), squeeze=False)
    sty = {"B": ("#2a6fdb", "o-", "B: independent sampling"),
           "C best-rho": ("#c0392b", "s-", "C: MCMC, ρ fit"),
           "C rho=0.0": ("#e8a09a", "^--", "C: MCMC, ρ=0 (restarts only)"),
           "C rho=1.0": ("#7b241c", "v--", "C: MCMC, ρ=1 (pure local walk)")}
    for ax, d in zip(axes[0], ds):
        x = s[s.dataset == d]
        ks = sorted(x.K.dropna().unique()); ks = [k for k in ks if np.isfinite(k)]
        for m, (c, mk, lab) in sty.items():
            y = x[x.model == m].set_index("K").test_ll_per_clue
            ax.plot(range(len(ks)), [y.get(k, np.nan) for k in ks], mk, color=c, label=lab, ms=4)
        inf = x[x.model == "B=C"].test_ll_per_clue
        if len(inf):
            ax.axhline(inf.iloc[0], color="#555", ls=":", label="K=∞ (B = C)")
        ax.set_xticks(range(len(ks)), [str(int(k)) for k in ks])
        ax.set_xlabel("K (candidates considered)"); ax.set_ylabel("held-out log-lik per clue")
        ax.set_title({"cultural_codes": "Cultural Codes, 2–3 targets (1 split)",
                      "connector": "Connector (3-fold CV)"}.get(d, d), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "heldout_vs_K.png"), dpi=160); plt.close(fig)

    summ = {}
    sig = pd.read_csv(os.path.join(OUT, "signatures_items.csv"))
    g = sig.groupby(["dataset", "model", "K"], dropna=False).apply(
        lambda z: pd.Series(dict(hop_mean=np.average(z.hop_mean, weights=z.n),
                                 hop_max=np.average(z.hop_max, weights=z.n)))).reset_index()
    g.to_csv(os.path.join(OUT, "signatures_summary.csv"), index=False)
    summ["hops"] = g.round(3).to_dict(orient="records")
    fig, axes = plt.subplots(1, len(ds), figsize=(6.2 * len(ds), 3.8), squeeze=False)
    lab = {"B": ("#2a6fdb", "B sampling"), "C": ("#c0392b", "C MCMC (ρ fit)"), "C1": ("#7b241c", "C MCMC ρ=1")}
    for ax, d in zip(axes[0], ds):
        x = g[g.dataset == d]
        ks = sorted(k for k in x.K.dropna().unique() if np.isfinite(k))
        for m, (c, l) in lab.items():
            y = x[x.model == m].set_index("K").hop_max
            ax.plot(range(len(ks)), [y.get(k, np.nan) for k in ks], "o-", color=c, label=l, ms=4)
        ax.axhline(x[x.model == "human"].hop_max.iloc[0], color="k", label="human")
        binf = x[(x.model == "B") & np.isinf(x.K)].hop_max
        if len(binf):
            ax.axhline(binf.iloc[0], color="#555", ls=":", label="K=∞")
        ax.set_xticks(range(len(ks)), [str(int(k)) for k in ks]); ax.set_xlabel("K")
        ax.set_ylabel("SWOW hops to farthest target"); ax.set_title(d, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "hop_distance_vs_K.png"), dpi=160); plt.close(fig)

    p = os.path.join(OUT, "connector_rt.csv")
    if os.path.exists(p):
        rt = pd.read_csv(p)
        r = {}
        for c in [c for c in rt.columns if c.startswith(("B_steps", "C_steps", "qH"))] + ["maxU"]:
            r[c] = round(float(spearmanr(rt[c], rt.median_rt).statistic), 3)
        r["n_pairs"] = len(rt)
        summ["rt_spearman_with_median_human_RT"] = r
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(summ.get("rt_spearman_with_median_human_RT", {}), indent=1))
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
