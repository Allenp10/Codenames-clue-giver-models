"""Kumar & Hawkins (2025) vs. our models A and B, held out, same footing.

Datasets
  cc         Cultural Codes 2- and 3-target turns (single-target rows dropped,
             as agreed for the clue-search fit). One random 50/50 train/test
             split of the in-vocabulary rows (seed 0).
  connector  Connector, 5-fold CV over the 60 word pairs (run_cv.connector_folds).

Models (each fitted on train only, scored on test; LL in nats per human clue,
all normalised over the same vocabulary V(x) = legal_candidates)
  KH-grid      faithful K&H: their parameter grid, no lapse
  KH+lapse     K&H, alpha / w / lapse continuous, best budget on train
  A            ExactSpeaker (L0), = exact RSA-style speaker over the lexicon
  B-both-16    SamplingSpeaker, compound-cue seeding, K = 16
  B-both-inf   same, K -> infinity
  B-one-inf    one-target seeding, K -> infinity
  (ablations, --tag ablations) KH-search-only (w=1), KH-prag-only (w=0),
               B-both-1 (K=1: pure SWOW association, ignores the board)
  every A/B model is run without and with the shared lapse (suffix "+lapse")
Also: uniform floor -log|V(x)|.

    python run_baselines.py                    # both datasets, ~30-40 min on 4 cores
    python run_baselines.py --datasets cc --quick
    python run_baselines.py --datasets cc --tag ablations \
        --models KH-grid,KH-search-only,KH-prag-only,B-both-1+lapse   # K&H's own ablations
Writes results/baselines/{summary.csv, item_ll.csv, params.csv, paired.csv, summary.png}
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

import baselines_kh as kh
from datasets import connector_items, cultural_codes_items
from models import ExactSpeaker, SamplingSpeaker, fit
from run_cv import connector_folds
from semantics import HERE, Lexicon

OUT = os.path.join(HERE, "results", "baselines")
CC_LAM = 5.6          # as in run_cv.py: lambda fixed for Cultural Codes
G = {}


# ------------------------------------------------------------------ lapse
class Lapsed:
    """Wrap an A/B model with the shared lapse (1-l) P + l/|V|.
    The lapse is stored as a logit in model.p['lapse_x'] so models.fit()
    optimises it on an unbounded scale."""

    def __init__(self, base, lapse=0.02):
        self.base = base
        self.p = base.p
        self.p["lapse_x"] = float(np.log(lapse / (1 - lapse)))

    def logp(self, it):
        lp = self.base.logp(it)
        l = 1 / (1 + np.exp(-self.p["lapse_x"]))
        return np.logaddexp(np.log1p(-l) + lp, np.log(l / len(lp)))


def make_ab(lex, name, dataset):
    lapse = name.endswith("+lapse")
    core = name.replace("+lapse", "")
    if core == "A":
        m = ExactSpeaker(lex, lam=6.0, beta=2.5, omega=1.0, listener="L0")
        free = ["lam", "beta", "omega"]
    elif core.endswith("-1"):                 # K = 1: pure association, board ignored
        m = SamplingSpeaker(lex, K=1, alpha=8.0, omega=0.5, eps=0.3,
                            seed_mode=core.split("-")[1], retrieval="swow")
        free = ["alpha", "omega", "eps"]
        if lapse:
            m = Lapsed(m)
            free = free + ["lapse_x"]
        return m, free
    else:
        _, seed, K = core.split("-")
        K = np.inf if K == "inf" else int(K)
        m = SamplingSpeaker(lex, K=K, lam=8.0, beta=1.0, alpha=8.0, omega=0.5, eps=0.3,
                            listener="L0", seed_mode=seed, retrieval="swow")
        free = ["lam", "beta", "alpha", "omega", "eps"]
    if dataset == "cc":                       # same convention as run_cv.py
        m.p["lam"], m.p["kappa"] = CC_LAM, 0.5
        free = [f for f in free if f != "lam"] + ["kappa"]
    if lapse:
        m = Lapsed(m)
        free = free + ["lapse_x"]
    return m, free


AB_MODELS = ["A", "A+lapse", "B-both-16", "B-both-16+lapse", "B-both-inf",
             "B-both-inf+lapse", "B-one-inf+lapse"]


def item_lls(model, items):
    out = []
    for it in items:
        if len(it.clue_pos):
            lp = model.logp(it)
            order = np.argsort(-lp)
            rank = np.empty(len(lp), int); rank[order] = np.arange(1, len(lp) + 1)
            out.append((float(np.dot(it.clue_w, lp[it.clue_pos])), float(it.clue_w.sum()),
                        float(np.dot(it.clue_w, rank[it.clue_pos] <= 5))))
        else:
            out.append((np.nan, 0.0, 0.0))
    return out


def job(args):
    dataset, name, fold = args
    train, test = G["splits"][dataset][fold]
    lex = G["lex"]
    t = time.time()
    if name.startswith("KH"):
        m = kh.KHSpeaker(lex)
        if name == "KH-grid":
            nll = kh.fit_grid(m, train)
        elif name == "KH-search-only":            # K&H's own ablation: w = 1
            nll = kh.fit_grid(m, train, ws=[1])
        elif name == "KH-prag-only":              # K&H's own ablation: w = 0
            nll = kh.fit_grid(m, train, ws=[0])
        else:
            nll = kh.fit_continuous(m, train, fit_lapse=True)
    elif name == "uniform":
        m, nll = None, np.nan
    else:
        m, free = make_ab(lex, name, dataset)
        nll = fit(m, train, free, maxiter=G["maxiter"])
    if m is None:
        res = [(-float(it.clue_w.sum()) * np.log(len(it.cand)), float(it.clue_w.sum()), 0.0)
               if len(it.clue_pos) else (np.nan, 0.0, 0.0) for it in test]
        params = {}
    else:
        res = item_lls(m, test)
        params = {k: (1 / (1 + np.exp(-v)) if k == "lapse_x" else v) for k, v in m.p.items()}
        params = {("lapse" if k == "lapse_x" else k): v for k, v in params.items()}
    rows = [dict(dataset=dataset, model=name, fold=fold, item=G["ids"][dataset][fold][i],
                 ll=r[0], n=r[1], top5=r[2]) for i, r in enumerate(res)]
    return dict(dataset=dataset, model=name, fold=fold, train_nll=nll, secs=time.time() - t,
                **{f"p_{k}": v for k, v in params.items()}), rows


def paired_bootstrap(il, ref, n_boot=5000, seed=0):
    """Difference in LL per clue (model - ref), resampling test items
    (boards) with replacement; items are aligned by (fold, item)."""
    rng = np.random.default_rng(seed)
    out = []
    for (d, m), g in il.groupby(["dataset", "model"]):
        if m == ref:
            continue
        r = il[(il.dataset == d) & (il.model == ref)]
        x = g.merge(r, on=["fold", "item"], suffixes=("", "_ref")).dropna(subset=["ll", "ll_ref"])
        x = x[x.n > 0]
        diff = x.ll.to_numpy() - x.ll_ref.to_numpy(); n = x.n.to_numpy()
        est = diff.sum() / n.sum()
        idx = rng.integers(0, len(x), (n_boot, len(x)))
        bs = diff[idx].sum(1) / n[idx].sum(1)
        out.append(dict(dataset=d, model=m, ref=ref, diff_per_clue=est,
                        ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                        p_le_0=float((bs <= 0).mean()), n_items=len(x)))
    return pd.DataFrame(out)


def plot(summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = list(summ.dataset.unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(5.6 * len(ds), 3.8), squeeze=False)
    col = {"KH": "#c0392b", "A": "#e07b00", "B": "#2a6fdb", "u": "#999999"}
    for ax, d in zip(axes[0], ds):
        s = summ[(summ.dataset == d) & (summ.model != "uniform")].sort_values("ll_per_clue")
        cs = [col[m[:2] if m.startswith("KH") else m[0]] for m in s.model]
        ax.hlines(range(len(s)), -20, s.ll_per_clue, color="#dddddd", lw=1)
        ax.scatter(s.ll_per_clue, range(len(s)), color=cs, s=36, zorder=3)
        for y, v in enumerate(s.ll_per_clue):
            ax.text(v + 0.05, y, f"{v:.2f}", va="center", fontsize=7)
        ax.set_yticks(range(len(s)), s.model, fontsize=8)
        u = summ[(summ.dataset == d) & (summ.model == "uniform")].ll_per_clue
        lo = min(s.ll_per_clue.min(), u.iloc[0] if len(u) else 0) - 0.3
        ax.set_xlim(lo, s.ll_per_clue.max() + 0.5)
        if len(u):
            ax.axvline(u.iloc[0], color="#999999", ls="--", lw=1)
            ax.text(u.iloc[0], len(s) - 0.5, " uniform", fontsize=7, color="#666666")
        ax.set_xlabel("held-out log-lik per clue (higher is better)")
        ax.set_title({"cc": "Cultural Codes, 2–3 targets (test half)",
                      "connector": "Connector (5-fold CV)"}[d], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def replot():
    summ = pd.read_csv(os.path.join(OUT, "summary.csv"))
    plot(summ, os.path.join(OUT, "summary.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cc,connector")
    ap.add_argument("--models", default=",".join(["uniform", "KH-grid", "KH+lapse"] + AB_MODELS))
    ap.add_argument("--quick", action="store_true", help="fewer optimiser steps, 3 Connector folds")
    ap.add_argument("--tag", default="", help="write to results/baselines/<tag>/")
    ap.add_argument("--cc_max", type=int, default=0, help="cap on CC items (0 = all)")
    ap.add_argument("--drop_missing_board", action="store_true",
                    help="CC: drop turns with a board word that has no SWOW cue row (as run_team_split.py)")
    ap.add_argument("--drop_missing", action="store_true",
                    help="CC: drop turns with a TARGET that has no SWOW cue row (as run_team_split.py)")
    ap.add_argument("--cv_folds", type=int, default=0,
                    help="CC: the same K folds as run_team_split.py --folds K (seed 42)")
    ap.add_argument("--team_split", action="store_true",
                    help="CC: use the team split of run_team_split.py (seed 42, 20%% test) instead of 50/50 seed 0")
    args = ap.parse_args()
    global OUT
    if args.tag:
        OUT = os.path.join(OUT, args.tag)
    os.makedirs(OUT, exist_ok=True)
    G["maxiter"] = 80 if args.quick else 150
    lex = G["lex"] = Lexicon.load(space="swow")
    G["splits"], G["ids"] = {}, {}
    all_items = []
    for d in args.datasets.split(","):
        if d == "cc":
            its = [it for it in cultural_codes_items(lex, n_items=0, max_targets=3, min_targets=2)  # 2-3 targets only: preparing all 7.7k turns needs ~19 GB
                   if len(it.targets) >= 2]
            if args.drop_missing_board or args.drop_missing:
                has_row = np.asarray(lex.W.sum(1)).ravel() > 0
                its = [it for it in its if all(has_row[lex.idx[w]] for w in
                                               (it.board if args.drop_missing_board else it.targets))]
            rng = np.random.default_rng(0)
            perm = rng.permutation(len(its))
            if args.cc_max:
                perm = perm[:args.cc_max]
            h = len(perm) // 2
            if args.team_split:      # same rows as run_team_split.py: first 20% of the seed-42 shuffle is test
                perm = np.random.default_rng(42).permutation(len(its))
                k = int(round(0.2 * len(perm)))
                perm = np.concatenate([perm[k:], perm[:k]]); h = len(perm) - k
            G["splits"][d] = [([its[i] for i in perm[:h]], [its[i] for i in perm[h:]])]
            G["ids"][d] = [list(perm[h:])]
            if args.cv_folds:        # same folds as run_team_split.py --folds K
                perm = np.random.default_rng(42).permutation(len(its))
                fold_of = np.empty(len(its), int); fold_of[perm] = np.arange(len(its)) % args.cv_folds
                G["splits"][d] = [([its[i] for i in range(len(its)) if fold_of[i] != f],
                                   [its[i] for i in range(len(its)) if fold_of[i] == f]) for f in range(args.cv_folds)]
                G["ids"][d] = [[i for i in range(len(its)) if fold_of[i] == f] for f in range(args.cv_folds)]
            all_items += its
            print(f"[cc] {len(its)} in-vocab 2-3 target rows; train {h}, test {len(perm) - h}")
        else:
            its = connector_items(lex)
            folds = connector_folds(its, k=3 if args.quick else 5)
            G["splits"][d] = folds
            G["ids"][d] = [[f"{t.targets[0]}-{t.targets[1]}" for t in te] for _, te in folds]
            all_items += its
            print(f"[connector] {len(its)} pairs, {len(folds)} folds")
    # K&H ingredients: walks from every target, embeddings
    targets = sorted(set(w for it in all_items for w in it.targets))
    counts = kh.walk_counts(targets)
    kh.KHSpeaker.prepare(all_items, lex, kh.KHEmbeddings(), counts, kh.walk_vocab())
    jobs = [(d, m, f) for d in G["splits"] for m in args.models.split(",")
            for f in range(len(G["splits"][d]))]
    jobs.sort(key=lambda j: ("16" not in j[1], "inf" not in j[1], j[0] != "cc"))
    print(f"{len(jobs)} fits")
    fits, rows = [], []
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for f, r in pool.imap_unordered(job, jobs):
            fits.append(f); rows += r
            ll = np.nansum([x["ll"] for x in r]) / max(sum(x["n"] for x in r), 1)
            print(f"  {f['dataset']:10s} {f['model']:18s} fold={f['fold']} test LL/clue={ll:.3f} "
                  f"({f['secs']:.0f}s)", flush=True)
    il = pd.DataFrame(rows)
    il.to_csv(os.path.join(OUT, "item_ll.csv"), index=False)
    pd.DataFrame(fits).sort_values(["dataset", "model", "fold"]).to_csv(os.path.join(OUT, "params.csv"), index=False)
    summ = il[il.n > 0].groupby(["dataset", "model"]).apply(
        lambda g: pd.Series(dict(ll_per_clue=g.ll.sum() / g.n.sum(), top5=g.top5.sum() / g.n.sum(),
                                 n_clues=int(g.n.sum()), n_items=len(g)))).reset_index()
    summ = summ.sort_values(["dataset", "ll_per_clue"], ascending=[True, False])
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    refs = [r for r in ("KH+lapse", "KH-grid") if r in set(il.model)]
    pb = pd.concat([paired_bootstrap(il, r) for r in refs]) if refs else pd.DataFrame()
    pb.to_csv(os.path.join(OUT, "paired.csv"), index=False)
    plot(summ, os.path.join(OUT, "summary.png"))
    print(summ.to_string(index=False))
    print(pb.to_string(index=False))


if __name__ == "__main__":
    main()
