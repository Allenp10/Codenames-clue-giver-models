"""Figure for the posterior-predictive checks (reads results/wc_checks/ppc_*.csv)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "wc_checks" + {"vec": "", "swow": "_swowmem", "final": "_final"}[os.environ.get("WC_MEMORY", "vec")])
INK, MUTED, BLUE, GRID, RED = "#1d1d1f", "#6b7280", "#2a6fdb", "#e5e7eb", "#c0392b"
s = pd.read_csv(os.path.join(OUT, "ppc_summary.csv"), index_col=0)
t = pd.read_csv(os.path.join(OUT, "ppc_turns.csv")); hum = t[t.model == "Human"]
bi = np.random.default_rng(0).integers(0, len(hum), (4000, len(hum)))
models = [m for m in ["rich:back+two", "B-inf", "B-16", "C-64", "no-board", "B-1", "A", "K&H"] if m in s.index]
LAB = {"rich:back+two": "B+", "K&H": "K&H (shared emb.)" if os.environ.get("WC_MEMORY") == "final" else "K&H"}
SPACE = "word-vector" if os.environ.get("WC_MEMORY", "vec") == "vec" else "SWOW"
panels = [("assoc_any", "Clue is a forward SWOW\nassociate of ≥1 target"), ("assoc_all", "... of every target"),
          ("sim_mean", f"Mean similarity to targets\n({SPACE} space)"), ("margin", "Weakest target minus\nclosest other board word"),
          ("logfreq", "Clue word frequency\n(z log)"), ("p_win_L0", "P(literal guesser picks\nall targets first)")]
fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
for ax, (k, lab) in zip(axes.ravel(), panels):
    h = s.loc["Human", k]
    y = np.arange(len(models))[::-1]
    v = hum[k].to_numpy(); lo, hi = np.percentile(v[bi].mean(1), [2.5, 97.5])
    ax.axvspan(lo, hi, color=RED, alpha=0.12, lw=0, zorder=0)
    ax.axvline(h, color=RED, lw=2, zorder=1)
    ax.scatter(s.loc[models, k], y, s=46, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
    ax.set_yticks(y, [LAB.get(m, m) for m in models], color=INK); ax.set_title(lab, fontsize=9.5, color=INK)
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5); ax.locator_params(axis="x", nbins=5)
    ax.text(h, -0.75, " human", color=RED, fontsize=8, va="center")
    ax.set_ylim(-1.1, len(models) - 0.5)
fig.suptitle(f"Simulated clues vs human clues ({len(hum)} turns; dot = model mean, red line = humans,\nshaded = 95% bootstrap interval of the human mean)",
             fontsize=10.5, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "ppc_stats.png"), dpi=180); fig.savefig(os.path.join(OUT, "ppc_stats.pdf"))
