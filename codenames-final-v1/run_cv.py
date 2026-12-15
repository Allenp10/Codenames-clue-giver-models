"""Held-out comparison of all model variants (the main analysis, v2).

Connector: 5-fold cross-validation over the 60 word pairs (stratified by
difficulty). Cultural Codes: separate random train / test sets of clues.
Every model is fitted on the training items only and scored on the test items.

Variants (all share the same utility; see models.py):
  A-L0          exact speaker, literal guesser
  A-L1          exact speaker, pragmatic (RSA) guesser
  B-one-L0      sampling speaker, SWOW retrieval seeded by ONE target     (main)
  B-both-L0     sampling speaker, SWOW retrieval seeded by BOTH targets   (check)
  B-one-L1      sampling speaker approximating an RSA speaker
  B-vecq-L0     sampling speaker, vector-based retrieval (v1 of the model)
Similarity space for the guesser: SWOW associations ('swow'), plus A-L0 and
B-one-L0 in the word-vector space ('vec') for comparison.

    python run_cv.py                 # ~1 h on 4 cores
    python run_cv.py --quick         # coarse, ~10 min
Writes results/cv_*.csv, results/cv_*.png, results/cv_summary.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from datasets import connector_items, cultural_codes_items
from models import ExactSpeaker, SamplingSpeaker, evaluate, fit, neg_loglik, utility
from semantics import HERE, Lexicon

OUT = os.path.join(HERE, "results")
FULL_K = [1, 2, 4, 8, 16, 32, 64, np.inf]
SHORT_K = [1, 4, 16, 64, np.inf]

# name -> (model class, kwargs, K grid key, space)
VARIANTS = {
    "A-L0":       ("A", dict(listener="L0"), None, "swow"),
    "A-L1":       ("A", dict(listener="L1"), None, "swow"),
    "B-one-L0":   ("B", dict(listener="L0", seed_mode="one", retrieval="swow"), "full", "swow"),
    "B-both-L0":  ("B", dict(listener="L0", seed_mode="both", retrieval="swow"), "short", "swow"),
    "B-one-L1":   ("B", dict(listener="L1", seed_mode="one", retrieval="swow"), "short", "swow"),
    "B-vecq-L0":  ("B", dict(listener="L0", seed_mode="one", retrieval="vec"), "short", "swow"),
    "A-L0 [vec]": ("A", dict(listener="L0"), None, "vec"),
    "B-one-L0 [vec]": ("B", dict(listener="L0", seed_mode="one", retrieval="swow"), "short", "vec"),
}

G = {}   # globals shared with forked workers


def make(lex, variant, K=None):
    kind, kw, _, _ = VARIANTS[variant]
    if kind == "A":
        return ExactSpeaker(lex, lam=6.0, beta=2.5, omega=1.0, **kw)
    return SamplingSpeaker(lex, K=K, lam=8.0, beta=1.0, alpha=8.0, omega=0.5, eps=0.3, **kw)


def free_params(variant, K, use_kappa, fix_lam):
    kind = VARIANTS[variant][0]
    lam = () if fix_lam else ("lam",)
    kap = ("kappa",) if use_kappa else ()
    if kind == "A":
        return lam + ("beta", "omega") + kap
    if K == 1:
        return ("alpha", "omega", "eps")
    return lam + ("beta", "alpha", "omega", "eps") + kap


def job(args):
    dataset, variant, K, fold = args
    space = VARIANTS[variant][3]
    lex = G["lex"][space]
    train, test = G["splits"][(dataset, space)][fold]
    m = make(lex, variant, K)
    use_kappa = fix_lam = dataset == "cultural_codes"
    if use_kappa:
        # λ is poorly identified with single targets (it drifts to 0 and
        # makes κ meaningless), so fix it at the Connector estimate
        m.p["lam"], m.p["kappa"] = G["cc_lam"], 0.5
    free = free_params(variant, K, use_kappa, fix_lam)
    t = time.time()
    nll_tr = fit(m, train, free, maxiter=G["maxiter"])
    ev = evaluate(m, test)
    diag = diagnostics(m, test)
    return dict(dataset=dataset, variant=variant, K=K, fold=fold, n_free=len(free),
                train_nll=nll_tr, test_nll=ev["nll"], test_n=ev["n"],
                test_top5=ev["top5"], test_top10=ev["top10"], secs=time.time() - t,
                **{f"p_{k}": v for k, v in m.p.items()}, **diag)


def diagnostics(m, items):
    """Model-predicted vs human values of the qualitative signatures on the
    test items, measured in BOTH similarity spaces (avoids measuring in the
    space the model itself uses)."""
    out = {}
    for space in ("vec", "swow"):
        lop_h, lop_m, ass_h, ass_m = [], [], [], []
        for it in items:
            if not len(it.clue_pos):
                continue
            S = it.S_vec if space == "vec" else it.S
            if space == "swow" and it.S is it.S_vec:      # model run in vec space
                continue
            pr = np.exp(m.logp(it))
            n = len(it.targets)
            if n == 2:
                a = np.abs(S[:, 0] - S[:, 1]).astype(float)
                lop_h.append(np.average(a[it.clue_pos], weights=it.clue_w)); lop_m.append(pr @ a)
            if it.assassins:
                d = S[:, n:n + len(it.assassins)].max(axis=1).astype(float)
                ass_h.append(np.average(d[it.clue_pos], weights=it.clue_w)); ass_m.append(pr @ d)
        if lop_h:
            out[f"lop_{space}_human"] = float(np.sum(lop_h)); out[f"lop_{space}_model"] = float(np.sum(lop_m))
            out[f"lop_{space}_n"] = len(lop_h)
        if ass_h:
            out[f"ass_{space}_human"] = float(np.sum(ass_h)); out[f"ass_{space}_model"] = float(np.sum(ass_m))
            out[f"ass_{space}_n"] = len(ass_h)
    return out


def connector_folds(items, k=5, seed=0):
    rng = np.random.default_rng(seed)
    fold_of = {}
    for lvl in sorted(set(it.meta["level"] for it in items)):
        idx = [i for i, it in enumerate(items) if it.meta["level"] == lvl]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            fold_of[i] = j % k
    return [([it for i, it in enumerate(items) if fold_of[i] != f],
             [it for i, it in enumerate(items) if fold_of[i] == f]) for f in range(k)]


def summarise(df):
    rows = []
    for (d, v, K), g in df.groupby(["dataset", "variant", "K"], dropna=False):
        n = g.test_n.sum()
        r = dict(dataset=d, variant=v, K=K, test_ll_per_clue=-g.test_nll.sum() / n,
                 test_nll=g.test_nll.sum(), test_top5=np.average(g.test_top5, weights=g.test_n),
                 n_test=int(n))
        for c in [c for c in g.columns if c.startswith(("lop_", "ass_")) and not c.endswith("_n")]:
            base = c.rsplit("_", 1)[0]
            r[c] = g[c].sum() / g[base + "_n"].sum()
        for c in [c for c in g.columns if c.startswith("p_")]:
            r[c] = g[c].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def plot(summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"B-one-L0": "#2a6fdb", "B-both-L0": "#7a3fc0", "B-one-L1": "#13a39a",
              "B-vecq-L0": "#999999", "B-one-L0 [vec]": "#9bbcf0"}
    acol = {"A-L0": "#e07b00", "A-L1": "#b8860b", "A-L0 [vec]": "#f3c48b"}
    ds = list(summ.dataset.unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(6.2 * len(ds), 4.4), squeeze=False)
    for ax, d in zip(axes[0], ds):
        s = summ[summ.dataset == d]
        ks = sorted(s.K.dropna().unique(), key=lambda k: (np.isinf(k), k))
        xpos = {k: i for i, k in enumerate(ks)}
        for v, c in colors.items():
            b = s[s.variant == v].dropna(subset=["K"])
            if len(b):
                b = b.sort_values("K", key=lambda x: x.replace(np.inf, 1e9))
                ax.plot([xpos[k] for k in b.K], b.test_ll_per_clue, "o-", color=c, label=v, ms=4)
        for v, c in acol.items():
            a = s[s.variant == v]
            if len(a):
                ax.axhline(a.test_ll_per_clue.iloc[0], color=c, ls="--", label=v)
        ax.set_xticks(range(len(ks)), [str(int(k)) if np.isfinite(k) else "∞" for k in ks])
        ax.set_xlabel("K (candidates retrieved)")
        ax.set_ylabel("held-out log-lik per clue")
        ax.set_title({"connector": "Connector (5-fold CV)",
                      "cultural_codes": "Cultural Codes (train/test)"}.get(d, d), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_diagnostics(summ, path):
    """Lopsidedness of two-target clues: humans vs. models, in both spaces."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summ[summ.dataset == "connector"]
    pick = [("A-L0", np.nan, "A exact", "#e07b00"),
            ("B-one-L0", 16, "B one-target, K=16", "#2a6fdb"),
            ("B-both-L0", 16, "B both-targets, K=16", "#7a3fc0"),
            ("B-one-L0", 1, "free association (K=1)", "#999999")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, sp, title in zip(axes, ("vec", "swow"), ("measured in word-vector space",
                                                       "measured in SWOW space")):
        vals = [s[f"lop_{sp}_human"].dropna().iloc[0]]
        for v, K, _, _ in pick:
            r = s[(s.variant == v) & ((s.K == K) | (np.isnan(K) & s.K.isna()))]
            vals.append(r[f"lop_{sp}_model"].iloc[0])
        ax.bar(range(5), vals, color=["#222222"] + [c for *_, c in pick])
        ax.set_xticks(range(5), ["human"] + [l for _, _, l, _ in pick], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("|s(c,t1) − s(c,t2)|")
        ax.set_title(f"Connector clue lopsidedness, {title}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="connector,cultural_codes")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--n_cc", type=int, default=300, help="Cultural Codes clues per split")
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    if args.replot:
        summ = pd.read_csv(os.path.join(OUT, "cv_summary.csv"))
        plot(summ, os.path.join(OUT, "cv_heldout.png"))
        plot_diagnostics(summ, os.path.join(OUT, "cv_lopsidedness.png"))
        return
    os.makedirs(OUT, exist_ok=True)
    G["maxiter"] = 80 if args.quick else 200
    G["cc_lam"] = 5.6   # A-L0 fit on Connector in the SWOW space
    variants = args.variants.split(",")
    spaces = sorted(set(VARIANTS[v][3] for v in variants))
    G["lex"] = {sp: Lexicon.load(space=sp) for sp in spaces}
    G["splits"] = {}
    jobs = []
    for d in args.datasets.split(","):
        for sp in spaces:
            lex = G["lex"][sp]
            if d == "connector":
                G["splits"][(d, sp)] = connector_folds(connector_items(lex), k=3 if args.quick else 5)
            else:
                its = cultural_codes_items(lex, n_items=2 * args.n_cc, seed=1)
                G["splits"][(d, sp)] = [(its[:len(its) // 2], its[len(its) // 2:])]
        nf = len(G["splits"][(d, spaces[0])])
        for v in variants:
            grid = {"full": FULL_K, "short": SHORT_K, None: [np.nan]}[VARIANTS[v][2]]
            if args.quick and VARIANTS[v][2]:
                grid = SHORT_K
            if d == "cultural_codes" and VARIANTS[v][3] == "vec":
                continue
            jobs += [(d, v, K, f) for K in grid for f in range(nf)]
    print(f"{len(jobs)} fits")
    jobs.sort(key=lambda j: (j[0] != "cultural_codes", -(j[2] if np.isfinite(j[2] or 0) else 999)))
    rows = []
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(f"  {r['dataset']:15s} {r['variant']:15s} K={r['K']} fold={r['fold']} "
                  f"test LL/clue={-r['test_nll'] / max(r['test_n'], 1):.3f} ({r['secs']:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "cv_folds.csv"), index=False)
    summ = summarise(df)
    summ.to_csv(os.path.join(OUT, "cv_summary.csv"), index=False)
    plot(summ, os.path.join(OUT, "cv_heldout.png"))
    plot_diagnostics(summ, os.path.join(OUT, "cv_lopsidedness.png"))
    print(summ[["dataset", "variant", "K", "test_ll_per_clue", "test_top5"]].to_string())


if __name__ == "__main__":
    main()
