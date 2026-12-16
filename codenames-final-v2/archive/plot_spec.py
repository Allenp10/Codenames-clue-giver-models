"""Paper figure from a run_spec.py folder:  python plot_spec.py results/spec_cv5"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = sys.argv[1]
s = pd.read_csv(os.path.join(d, "summary.csv")).set_index("model")
INK, MUTED, BLUE, GRID = "#1d1d1f", "#6b7280", "#2a6fdb", "#e5e7eb"
NAME = {"B-inf": "B, K = ∞ (memory × full listener)", "C-64": "C, MCMC search, K = 64", "B-16": "B, K = 16",
        "C-16": "C, MCMC search, K = 16", "no-board": "No-board control (memory × target sim.)",
        "walk-64": "Pure random walk, K = 64", "walk-16": "Pure random walk, K = 16",
        "B-1": "B, K = 1 (free association)", "A": "A, exact speaker, no memory", "K&H": "Kumar & Hawkins (2025)"}
m = [x for x in NAME if x in s.index][::-1]
y = np.arange(len(m)); n = int(s.n_test_clues.iloc[0])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.1]), sharey=True)
a1.barh(y, s.loc[m, "ll_per_clue"] - (-9.4), left=-9.4, height=0.55, color=BLUE)
for yi, v in zip(y, s.loc[m, "ll_per_clue"]): a1.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
a1.set_xlim(-9.4, -3.6); a1.set_yticks(y, [NAME[x] for x in m], fontsize=8.8, color=INK)
a1.set_xlabel(f"held-out log-likelihood per clue (nats, higher = better; uniform = {s.loc['uniform', 'll_per_clue']:.2f})", fontsize=9, color=MUTED)
r = s.loc[m]
a2.errorbar(r.diff_vs_Binf, y, xerr=[r.diff_vs_Binf - r.ci_lo, r.ci_hi - r.diff_vs_Binf], fmt="o", color=BLUE, ms=6, capsize=0, lw=2)
a2.axvline(0, color=INK, lw=1)
a2.set_xlabel("difference from B, K = ∞ (95% bootstrap CI)", fontsize=9, color=MUTED)
for ax in (a1, a2):
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ttl = "official team split" if "team" in d else "grouped 5-fold CV"
fig.suptitle(f"Cultural Codes, 2-3 targets, SWOW-clean boards: {ttl}, {n} held-out clues", fontsize=10.5, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(d, "figure.png"), dpi=180); fig.savefig(os.path.join(d, "figure.pdf"))
