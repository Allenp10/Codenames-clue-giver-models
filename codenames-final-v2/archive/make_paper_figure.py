"""Figure for the paper from a run_team_split.py results folder.

    python make_paper_figure.py results/cv5                 # after the 5-fold run
    python make_paper_figure.py results/team_split --kh -5.505
Left: held-out log-likelihood per clue for each model. Right: what each ingredient is
worth, as the paired difference from the full model (B, K = inf) with 95% bootstrap CI.
Writes <folder>/paper_figure.png and .pdf
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--kh", type=float, default=None, help="K&H held-out LL per clue on the same test rows (optional)")
ap.add_argument("--title", default="")
a = ap.parse_args()
s = pd.read_csv(os.path.join(a.folder, "summary.csv")).set_index("model")
n = int(s.n_test_clues.iloc[0])

NAME = {"B-inf": "Memory × full listener, K = ∞", "B-16": "Memory × full listener, K = 16",
        "no-board": "Memory × target similarity (no board)", "B-1": "Memory only (free association, K = 1)",
        "A": "Exact speaker, no memory (RSA-style)", "KH": "Kumar & Hawkins (search + pragmatics)"}
INK, MUTED, BLUE, GRID = "#1d1d1f", "#6b7280", "#2a6fdb", "#e5e7eb"
rows = [(m, s.ll_per_clue[m]) for m in ["B-inf", "B-16", "no-board", "B-1", "A"] if m in s.index]
if a.kh is not None:
    rows.append(("KH", a.kh))
rows.sort(key=lambda r: r[1])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.95))

y = np.arange(len(rows)); v = np.array([r[1] for r in rows])
lo = np.floor(v.min() * 4) / 4 - 0.15
ax.hlines(y, lo, v, color=GRID, lw=1.2, zorder=1)
ax.scatter(v, y, s=46, color=[BLUE if r[0] == "no-board" else INK for r in rows], zorder=3)
for yi, vi in zip(y, v):
    ax.text(vi + 0.035, yi, f"{vi:.2f}", va="center", ha="left", color=INK, fontsize=8.5)
ax.set_yticks(y, [NAME[r[0]] for r in rows])
ax.set_xlim(lo, v.max() + 0.28)
ax.set_xlabel("held-out log-likelihood per clue (nats; higher is better)")
ax.set_title(f"A  Model fit ({n} test clues; uniform = {s.ll_per_clue.get('uniform', np.nan):.2f})", loc="left", fontsize=9.5, color=INK)

d = [m for m in ["B-16", "no-board", "B-1", "A"] if m in s.index]
lab = {"B-16": "limit search to 16 candidates", "no-board": "remove board, assassin, guesser",
       "B-1": "remove all scoring (memory only)", "A": "remove memory (exact speaker)"}
yy = np.arange(len(d))[::-1]
est = s.diff_vs_ref[d].to_numpy(); l = s.ci_lo[d].to_numpy(); h = s.ci_hi[d].to_numpy()
bx.axvline(0, color=MUTED, lw=1)
bx.errorbar(est, yy, xerr=[est - l, h - est], fmt="o", color=INK, ecolor=INK, elinewidth=1.4, capsize=3, ms=5.5, zorder=3)
xr = max(0.08, h.max() + 0.05)
for yi, e in zip(yy, est):
    bx.text(xr + 0.24, yi, f"{e:+.3f}", va="center", ha="right", color=INK, fontsize=8.5)
bx.set_yticks(yy, [lab[m] for m in d])
bx.set_ylim(-0.6, len(d) - 0.3)
bx.set_xlim(min(l.min(), -0.05) - 0.05, xr + 0.25)
bx.set_xlabel("change in log-likelihood per clue vs full model (95% CI)")
bx.set_title("B  What each ingredient is worth", loc="left", fontsize=9.5, color=INK)
for x_ in (ax, bx):
    x_.spines[["top", "right", "left"]].set_visible(False); x_.tick_params(axis="y", length=0)
    x_.grid(axis="x", color=GRID, lw=0.6); x_.set_axisbelow(True)
if a.title:
    fig.suptitle(a.title, x=0.01, ha="left", fontsize=10.5, color=INK)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(a.folder, "paper_figure." + ext), dpi=200, bbox_inches="tight")
print("wrote", os.path.join(a.folder, "paper_figure.png"))
