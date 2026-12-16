"""Figures for model and parameter recovery (reads results/wc_checks/*_recovery.csv)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "wc_checks" + {"vec": "", "swow": "_swowmem", "final": "_final"}[os.environ.get("WC_MEMORY", "vec")])
INK, MUTED, BLUE, GRID = "#1d1d1f", "#6b7280", "#2a6fdb", "#e5e7eb"
FITS = ["B-inf", "B-16", "no-board", "B-1", "A", "K&H"]
GENS = FITS + ["C-64"]
mr = pd.read_csv(os.path.join(OUT, "model_recovery.csv"))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
for ax, crit in zip(axes[:1], ["AIC"]):
    win = mr.loc[mr.groupby("data")[crit].idxmin()]
    M = pd.crosstab(win.gen, win.fit).reindex(index=GENS, columns=FITS).fillna(0)
    M = M.div(M.sum(axis=1), axis=0)
    ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if v > 0: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if v > .6 else INK)
    ax.set_xticks(range(len(FITS)), FITS, rotation=30, fontsize=8.5); ax.set_yticks(range(len(GENS)), GENS, fontsize=8.5)
    ax.set_xlabel("best-fitting model"); ax.set_ylabel("simulated from")
    ax.set_title(f"Who wins ({crit}; BIC identical), 2 data sets per row", fontsize=10)
ax = axes[1]
mr["pc"] = mr.AIC / 2 / mr.groupby("data").data.transform("size").rdiv(1).rdiv(1).mul(0).add(564)
D = mr.pivot_table(index="gen", columns="fit", values="pc", aggfunc="mean").reindex(index=GENS, columns=FITS)
D = D.sub(D.min(axis=1), axis=0)
ax.imshow(np.minimum(D.values, 0.3), cmap="Blues_r", vmin=0, vmax=0.3)
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        v = D.values[i, j]; ax.text(j, i, f"{v:.3f}" if v < 1 else f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v < .1 else INK)
ax.set_xticks(range(len(FITS)), FITS, rotation=30, fontsize=8.5); ax.set_yticks(range(len(GENS)), GENS, fontsize=8.5)
ax.set_xlabel("fitted model"); ax.set_title("How far behind the winner (AIC/2 per clue, nats)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "model_recovery.png"), dpi=180)
# paired gap table: for each generator, mean (fit NLL - generator's own NLL) per clue
n = mr.groupby("data").size()
pr = pd.read_csv(os.path.join(OUT, "param_recovery.csv"))
pr["gen"] = pr.data.str.split("|").str[1]
panels = [(g, q) for g, qs in [("B-inf", ["beta", "alpha", "omega", "eps", "kappa"]), ("no-board", ["beta", "alpha", "omega", "eps"]),
                               ("A", ["beta", "omega", "kappa"])] for q in qs]
fig, axes = plt.subplots(3, 5, figsize=(12, 7.2))
for ax in axes.ravel(): ax.axis("off")
rows = {"B-inf": 0, "no-board": 1, "A": 2}
col = {"B-inf": 0, "no-board": 0, "A": 0}
stats = []
for g, q in panels:
    ax = axes[rows[g], col[g]]; col[g] += 1; ax.axis("on")
    d = pr[pr.gen == g]; x, y = d[f"true_{q}"], d[f"hat_{q}"]
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max()); pad = (hi - lo) * .08 + 1e-9
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=1, ls="--")
    ax.scatter(x, y, s=34, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    r = np.corrcoef(x, y)[0, 1]; stats.append(dict(model=g, param=q, r=r, mean_abs_err=float(np.mean(np.abs(y - x)))))
    ax.set_title(f"{g}: {q}   r = {r:.2f}", fontsize=9.5, color=INK)
    ax.set_xlabel("true", fontsize=8, color=MUTED); ax.set_ylabel("recovered", fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7.5, colors=MUTED)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.suptitle("Parameter recovery on the team-spec boards (564 simulated clues per data set)", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "param_recovery.png"), dpi=170)
pd.DataFrame(stats).to_csv(os.path.join(OUT, "param_recovery_summary.csv"), index=False)
print(pd.DataFrame(stats).round(3).to_string(index=False))
