"""Final paper figure from a run_spec.py --final folder:  python plot_final.py results/spec_cv5_final

The final model, B+ with K = 16 sampled candidates, is not fitted by run_spec.py; its row is read from
results/bplus_k16_2026-12-15/<split>/ (made by bplus_k16/run_bplus_k.py) when that folder exists."""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = sys.argv[1]
s = pd.read_csv(os.path.join(d, "summary.csv")).set_index("model")
k16 = os.path.join(os.path.dirname(os.path.abspath(d)), "bplus_k16_2026-12-15", "team" if "team" in d else "cv5")
if os.path.exists(os.path.join(k16, "summary.csv")):
    ks = pd.read_csv(os.path.join(k16, "summary.csv")).set_index("model").loc["B+16"]
    kc = pd.read_csv(os.path.join(k16, "contrasts.csv")).set_index("contrast").loc["B+16 minus B-inf (final)"]
    s.loc["B+16", ["ll_per_clue", "top5", "diff_vs_Binf", "ci_lo", "ci_hi"]] = [ks.ll_per_clue, ks.top5, kc["diff"], kc.ci_lo, kc.ci_hi]
INK, MUTED, BLUE, ACC, GREY, GRID = "#1d1d1f", "#6b7280", "#2a6fdb", "#eb6834", "#9aa3af", "#e5e7eb"
NAME = {"B+16": "B+, K = 16  (final model)",
        "rich:back+two": "B+, K = ∞  (exact limit of the final model)",
        "rich:nb-back+two": "B+ without the board (no-board control)",
        "B-inf": "B, K = ∞  (forward memory × listener)", "C-64": "C, MCMC search, K = 64", "B-16": "B, K = 16",
        "C-16": "C, MCMC search, K = 16", "no-board": "B without the board (no-board control)",
        "walk-64": "Pure random walk, K = 64", "walk-16": "Pure random walk, K = 16",
        "B-1": "B, K = 1  (free association)", "A": "A, exact speaker, no memory",
        "K&H-shared": "Kumar & Hawkins, shared embedding", "K&H": "Kumar & Hawkins (2025), as published"}
m = [x for x in NAME if x in s.index][::-1]
col = [ACC if x.startswith("rich:") or x == "B+16" else GREY if x.startswith("K&H") or x == "A" else BLUE for x in m]
y = np.arange(len(m)); n = int(s.n_test_clues.iloc[0]); u = s.loc["uniform", "ll_per_clue"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw=dict(width_ratios=[1, 1.1]), sharey=True)
a1.barh(y, s.loc[m, "ll_per_clue"] - (-9.4), left=-9.4, height=0.58, color=col)
for yi, v in zip(y, s.loc[m, "ll_per_clue"]): a1.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
a1.set_xlim(-9.4, -3.4); a1.set_yticks(y, [NAME[x] for x in m], fontsize=8.8, color=INK)
a1.set_xlabel(f"Held-out log-likelihood per clue (nats; uniform = {u:.2f})", fontsize=9, color=MUTED)
r = s.loc[m]
for yi, x, lo, hi, c in zip(y, r.diff_vs_Binf, r.ci_lo, r.ci_hi, col):
    a2.plot([lo, hi], [yi, yi], color=c, lw=2.2); a2.plot([x], [yi], "o", color=c, ms=6.5, mec="white", mew=1.2)
a2.axvline(0, color=INK, lw=1)
a2.set_xlabel("Difference from B, K = ∞ (nats per clue; 95% CI, bootstrap over boards)", fontsize=9, color=MUTED)
for ax in (a1, a2):
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ttl = "official team split" if "team" in d else "grouped 5-fold cross-validation"
fig.suptitle(f"Cultural Codes, 2-3 targets, complete boards, SWOW-only models: {ttl}, {n} held-out clues", fontsize=10.5, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(d, "figure.png"), dpi=180); fig.savefig(os.path.join(d, "figure.pdf"))
print("wrote", os.path.join(d, "figure.png"))
