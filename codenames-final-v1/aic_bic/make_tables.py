"""Markdown tables for the write-up from results_<data>/table.csv."""
import sys
import numpy as np
import pandas as pd
d = sys.argv[1]
T = pd.read_csv(f"{sys.path[0]}/results_{d}/table.csv")
f = lambda x, n=1: f"{x:,.{n}f}"
print("| Model | k | NLL | AIC | ΔAIC | BIC | ΔBIC | Akaike weight | Held-out LL/clue | Rank: AIC / BIC / held-out |\n|---|---|---|---|---|---|---|---|---|---|")
for r in T.itertuples():
    print(f"| {r.model} | {r.k} | {f(r.nll)} | {f(r.AIC)} | {f(r.dAIC)} | {f(r.BIC)} | {f(r.dBIC)} | {r.AIC_weight:.3f} | {r.heldout_ll_per_clue:.3f} | {r.rank_AIC} / {r.rank_BIC} / {r.rank_heldout} |")
print()
gap = "gap_to_crowd" in T
print("| Model | Held-out LL/clue | Perplexity | Pseudo-R² | Top-1 | Top-5 | Top-10 | Median rank |" + (" Gap to crowd |" if gap else "") + "\n|---|---|---|---|---|---|---|---|" + ("---|" if gap else ""))
for r in T.sort_values("heldout_ll_per_clue", ascending=False).itertuples():
    print(f"| {r.model} | {r.heldout_ll_per_clue:.3f} | {f(r.perplexity)} | {r.pseudo_R2:.3f} | {100*r.top1:.1f}% | {100*r.top5:.1f}% | {100*r.top10:.1f}% | {f(r.median_rank, 0)} |" + (f" {r.gap_to_crowd:+.3f} |" if gap else ""))
# weights without the power-mean row; BIC with n = number of independent groups; lambda counted as free
S = T[T.model != "B+ power-mean"].copy()
for c in ("AIC", "BIC"):
    w = np.exp(-0.5 * (S[c] - S[c].min())); S[c + "_w2"] = w / w.sum()
print(S[["model", "AIC_w2", "BIC_w2"]].head(4).round(3).to_string(index=False))
ng = int(sys.argv[2])
T["BIC_groups"] = 2 * T.nll + T.k * np.log(ng)
T["k_lam"] = T.k + T.code_name.isin(["A", "B-16", "B-inf", "rich:back+two", "rich:back+two+pm", "C-16", "C-64", "walk-16", "walk-64", "C+-16", "C+-64", "walk+-16", "walk+-64"])
T["AIC_lam"] = 2 * T.nll + 2 * T.k_lam; T["BIC_lam"] = 2 * T.nll + T.k_lam * np.log(T.n)
for c in ("BIC_groups", "AIC_lam", "BIC_lam"):
    T["r_" + c] = T[c].rank().astype(int); T["d_" + c] = T[c] - T[c].min()
print(T[["model", "d_BIC_groups", "r_BIC_groups", "d_AIC_lam", "r_AIC_lam", "d_BIC_lam", "r_BIC_lam"]].round(1).to_string(index=False))
from scipy.stats import spearmanr
print("spearman AIC vs heldout", spearmanr(T.AIC, -T.heldout_ll_per_clue)[0], "BIC", spearmanr(T.BIC, -T.heldout_ll_per_clue)[0])
