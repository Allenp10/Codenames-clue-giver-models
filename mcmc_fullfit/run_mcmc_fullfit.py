"""Model C (MCMC speaker) with its own parameters fitted by maximum likelihood on ALL training turns.

In the final table (run_spec.py) the MCMC rows reuse the base model's fitted memory and
utility, and pick the two parameters the chain owns on a 3 x 5 grid, using 150 training
turns per fold:
    rho          probability of a local move (propose an associate of the current word)
    beta factor  multiplies the base model's fitted beta
Here those two parameters are fitted by maximum likelihood on every scorable training
turn of the fold, separately for K = 16 and K = 64:
    1. the same 3 x 5 grid, but evaluated on all training turns (kept as a reference);
    2. Nelder-Mead on (log beta factor, rho clipped to [0, 1]) from the best grid point
       (at most 24 likelihood evaluations);
    3. a restart from that optimum with a fresh simplex (at most 10 more; convergence check);
    4. the best of {optimum, grid points} on the TRAINING likelihood is used
       (the grid includes the boundaries rho = 0 and rho = 1 exactly).
The likelihood is nearly flat in rho and has two shallow modes (rho near 0 and, for K = 64,
rho near 0.87). --second_start refits one fold from another start; the start with the
lower training NLL is kept (used for cv5 fold 2, K = 64, on the B+ memory).
Everything else (memory q, lambda, kappa, eps, memory weights, beta) is the base model's
train-only fit for that fold, read from results/spec_<split>_final/params.csv.
The likelihood is exact (the chain's distribution is pushed forward, mcmc_speaker.py).

Data, folds, leakage groups and scoring are those of `run_spec.py --final`
(673 turns; cv5 = 568 scored clues; official team split = 100).

    python mcmc_fullfit/run_mcmc_fullfit.py --split cv5  --base rich:back+two
    python mcmc_fullfit/run_mcmc_fullfit.py --split team --base rich:back+two
    python mcmc_fullfit/run_mcmc_fullfit.py --split cv5  --base B-inf
Writes results/mcmc_fullfit_2026-12-15/<base>/<split>/{params.csv, grid_train.csv, item_ll.csv,
item_top5.csv, summary.csv}. Jobs and single likelihood evaluations are cached in <out>/jobs, so a
killed run resumes where it stopped.
The final results folders are only read, never written.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import explore_memory as em                              # noqa: E402
from mcmc_speaker import AssocGraph, MCMCSpeaker          # noqa: E402
from models import SamplingSpeaker                        # noqa: E402
from run_spec import MC_BF, MC_RHO, build_items, splits   # noqa: E402
from semantics import DATA, HERE, Lexicon                 # noqa: E402

G = {}
KS = [16, 64]


def base_params(f):
    prm = pd.read_csv(os.path.join(G["final"], "params.csv"))
    row = prm[(prm.model == G["base"]) & (prm.fold == f)].iloc[0]
    keys = ("beta", "alpha", "omega", "eps", "kappa", "lam") + (("gb", "g2") if G["base"].startswith("rich:") else ())
    return {k: float(row[k]) for k in keys}


def make_base(p, bf):
    if G["base"].startswith("rich:"):
        b, _ = em.make_rich(G["base"][5:], G["lex"])
    else:
        b = SamplingSpeaker(G["lex"], K=np.inf, seed_mode="both", retrieval="swow", listener="L0")
    b.p.update(p)
    b.p["beta"] = p["beta"] * bf
    return b


class FastMCMC(MCMCSpeaker):
    """Same local kernel as MCMCSpeaker._local_kernel, built faster: the graph is symmetric,
    so the transposed kernel reuses the graph's own sparsity pattern (one fixed permutation
    of the entries) instead of a sparse transpose per item. Same numbers up to rounding."""

    def _local_kernel(self, lpi, lw):
        from scipy import sparse
        g = self.g
        if "perm" not in G:
            G["perm"] = np.lexsort((g.row, g.col))            # entry order of the transpose
            assert np.array_equal(g.row[G["perm"]], g.col)
            G["deg"] = np.diff(g.A.indptr)
        ok = np.isfinite(lpi)
        h = (lpi - g.logd) if self.hastings else lw.copy()     # accept = min(1, exp(h[c'] - h[c]))
        h_src = np.where(ok, h, np.inf)                        # illegal source: never occupied, no outflow
        la = h[g.col] - np.repeat(h_src, G["deg"])             # illegal destination: -inf, rejected
        data = g.G * np.exp(np.minimum(0.0, la))
        stay = 1.0 - np.bincount(g.row, weights=data, minlength=g.n)
        Mt = sparse.csr_matrix((data[G["perm"]], g.col, g.A.indptr), shape=(g.n, g.n))
        return Mt, stay


def item_scores(it, p, bf, rhos, Ks):
    """log P_K(human clue) and top-5 hit for each rho (rows) and K (columns)."""
    with np.errstate(invalid="ignore"):
        res = FastMCMC(G["lex"], G["g"], base=make_base(p, bf)).forward_multi(it, Ks, rhos)
    pos = it.clue_pos[0]
    L = np.zeros((len(rhos), len(Ks))); T = np.zeros_like(L)
    for ri, rho in enumerate(rhos):
        for ki, K in enumerate(Ks):
            pk = np.clip(res[rho][K], 1e-300, None); lp = np.log(pk / pk.sum())
            L[ri, ki] = lp[pos]; T[ri, ki] = float((lp > lp[pos]).sum() < 5)
    return L, T


class Memo:
    """Likelihood evaluations saved as they are made, so a killed fit replays them and resumes."""

    def __init__(self, path):
        self.path = path
        self.d = pickle.load(open(path, "rb")) if os.path.exists(path) else {}

    def get(self, key, fn):
        if key not in self.d:
            self.d[key] = fn()
            pickle.dump(self.d, open(self.path + ".tmp", "wb")); os.replace(self.path + ".tmp", self.path)
        return self.d[key]


def job(arg):
    f, K = arg[:2]
    start = arg[2] if len(arg) > 2 else None                 # optional second start (beta factor, rho)
    path = os.path.join(G["out"], "jobs", f"fit_{f}_{K}{'_s2' if start else ''}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from scipy.optimize import minimize
    items, te, sc = G["items"], G["tests"][f], G["sc"]
    train = [items[i] for i in np.where(~te & sc)[0]]
    test_idx = np.where(te & sc)[0]
    p = base_params(f)
    t0 = time.time()
    hist = []
    memo = Memo(path.replace(".pkl", ".evals"))

    def nll(bf, rho):
        v = memo.get((bf, rho), lambda: -float(sum(item_scores(it, p, bf, [rho], [K])[0][0, 0] for it in train)))
        hist.append((bf, rho, v))
        return v

    # 1. the run_spec grid, on all training turns
    grid = np.zeros((len(MC_BF), len(MC_RHO)))
    for bi, bf in enumerate(MC_BF):
        grid[bi] = memo.get(("grid", bi), lambda: -sum(item_scores(it, p, bf, MC_RHO, [K])[0][:, 0] for it in train))
    bi, ri = np.unravel_index(np.argmin(grid), grid.shape)
    t_grid = time.time() - t0

    # 2-3. Nelder-Mead from the best grid point, then a restart from the optimum
    f_x = lambda x: nll(float(np.exp(x[0])), float(np.clip(x[1], 0.0, 1.0)))
    r0 = float(np.clip(MC_RHO[ri], 0.05, 0.95))
    x0 = np.array([np.log(MC_BF[bi]), r0])
    if start:
        r0 = float(start[1]); x0 = np.array([np.log(start[0]), r0])
    step = -0.15 if r0 > 0.5 else 0.15                       # first simplex stays inside [0, 1]
    opt = dict(xatol=1e-2, fatol=1e-2)
    r1 = minimize(f_x, x0, method="Nelder-Mead",
                  options=dict(maxfev=24, initial_simplex=np.vstack([x0, x0 + [0.25, 0], x0 + [0, step]]), **opt))
    x1 = np.array([r1.x[0], np.clip(r1.x[1], 0.0, 1.0)])
    step = -0.08 if x1[1] > 0.5 else 0.08
    r2 = minimize(f_x, x1, method="Nelder-Mead",
                  options=dict(maxfev=10, initial_simplex=np.vstack([x1, x1 + [0.1, 0], x1 + [0, step]]), **opt))
    bf_ml, rho_ml, nll_ml = float(np.exp(r2.x[0])), float(np.clip(r2.x[1], 0.0, 1.0)), float(r2.fun)

    # 4. keep whichever is best on the training likelihood (grid holds the exact boundaries)
    if grid[bi, ri] < nll_ml:
        bf_hat, rho_hat, nll_hat, src = MC_BF[bi], MC_RHO[ri], float(grid[bi, ri]), "grid point"
    else:
        bf_hat, rho_hat, nll_hat, src = bf_ml, rho_ml, nll_ml, "optimiser"

    res = [item_scores(items[i], p, bf_hat, [rho_hat], [K]) for i in test_idx]
    out = dict(fold=f, K=K, n_train=len(train), n_test=len(test_idx),
               beta_factor=bf_hat, rho=rho_hat, beta_base=p["beta"], beta_eff=p["beta"] * bf_hat,
               start="second start" if start else "best grid point", train_nll=nll_hat, train_ll_per_clue=-nll_hat / len(train), chosen_from=src,
               nll_first=float(r1.fun), nll_restart=float(r2.fun), nit_first=int(r1.nit), nit_restart=int(r2.nit),
               converged=bool(r2.success), n_evals=len(hist),
               grid_best_beta_factor=MC_BF[bi], grid_best_rho=MC_RHO[ri], grid_best_nll=float(grid[bi, ri]),
               grid=grid, hist=hist, test_idx=test_idx,
               test_ll=np.array([r[0][0, 0] for r in res]), test_top5=np.array([r[1][0, 0] for r in res]),
               secs_grid=t_grid, secs=time.time() - t0)
    pickle.dump(out, open(path, "wb"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="cv5", help="team | cv5")
    ap.add_argument("--base", default="rich:back+two", help="rich:back+two (B+) or B-inf")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--second_start", default="", help="fold,K,beta_factor,rho: refit that job from another start; "
                    "the start with the lower training NLL is reported")
    ap.add_argument("--ks", default="16,64", help="fit only these K now (tables are written once both are done)")
    a = ap.parse_args()
    G["base"] = a.base
    G["final"] = os.path.join(HERE, "results", f"spec_{a.split}_final")
    tag = "Bplus" if a.base == "rich:back+two" else a.base.replace(":", "_")
    out = G["out"] = os.path.join(HERE, "results", "mcmc_fullfit_2026-12-15", tag, a.split)
    os.makedirs(os.path.join(out, "jobs"), exist_ok=True)

    SamplingSpeaker.fallback = "swow"                        # --final: all-SWOW memory
    lex = G["lex"] = Lexicon.load(space="swow", casefold=True)
    items, rows, log = build_items(lex, "drop", full_board=True)
    em.add_memory_rows(items, lex)
    G["items"], G["g"] = items, AssocGraph(lex)
    tests = G["tests"] = splits(rows, a.split)
    sc = G["sc"] = np.array([len(it.clue_pos) > 0 for it in items])
    print("[data]", log, "test clues", int(sum((t & sc).sum() for t in tests)), flush=True)

    ks = [int(k) for k in a.ks.split(",")]
    jobs = [(f, K) for K in KS[::-1] if K in ks for f in range(len(tests))]      # long jobs first
    if a.second_start:
        f2, K2, b2, r2 = a.second_start.split(",")
        jobs.append((int(f2), int(K2), (float(b2), float(r2))))
    s2 = os.path.join(out, "jobs")
    jobs += [(int(n.split("_")[1]), int(n.split("_")[2]), (1.0, 0.5)) for n in sorted(os.listdir(s2))
             if n.endswith("_s2.pkl") and not a.second_start]             # already fitted: cached, start unused
    R = []
    with mp.get_context("fork").Pool(min(a.procs, len(jobs))) as pool:
        for r in pool.imap_unordered(job, jobs):
            R.append(r)
            print(f"  C-{r['K']} fold {r['fold']}: beta factor {r['beta_factor']:.3f} rho {r['rho']:.3f} "
                  f"({r['chosen_from']}; grid best {r['grid_best_beta_factor']}, {r['grid_best_rho']}) "
                  f"train nll {r['grid_best_nll']:.2f} -> {r['nll_first']:.2f} -> {r['nll_restart']:.2f} "
                  f"test {r['test_ll'].mean():.3f} ({r['secs']:.0f}s, {r['n_evals']} evals)", flush=True)
    if len(ks) == len(KS):
        report(out, a.split, a.base, rows, R)


def report(out, split, base, rows, R):
    best = {}
    for r in R:                                              # several starts: keep the lower training NLL
        k = (r["K"], r["fold"])
        if k not in best or r["train_nll"] < best[k]["train_nll"]:
            best[k] = r
    R = [best[k] for k in sorted(best)]
    drop = ("grid", "hist", "test_idx", "test_ll", "test_top5")
    pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in R]).to_csv(os.path.join(out, "params.csv"), index=False)
    pd.DataFrame([dict(fold=r["fold"], K=r["K"], beta_factor=bf, rho=rho, train_nll=r["grid"][bi, ri],
                       train_ll_per_clue=-r["grid"][bi, ri] / r["n_train"])
                  for r in R for bi, bf in enumerate(MC_BF) for ri, rho in enumerate(MC_RHO)]
                 ).to_csv(os.path.join(out, "grid_train.csv"), index=False)

    final = pd.read_csv(os.path.join(G["final"], "item_ll.csv"), index_col="csv_row")
    il = pd.DataFrame(index=final.index); t5 = pd.DataFrame(index=final.index)
    il["base"] = final[base]
    for r in R:
        il.loc[rows[r["test_idx"]], f"C-{r['K']} full fit"] = r["test_ll"]
        t5.loc[rows[r["test_idx"]], f"C-{r['K']} full fit"] = r["test_top5"]
    gridf = os.path.join(HERE, "results", "mcmc_on_bplus_2026-12-15", f"{split}_item_ll.csv") if base.startswith("rich:") \
        else os.path.join(G["final"], "item_ll.csv")
    gl = pd.read_csv(gridf, index_col="csv_row").reindex(il.index)
    for K in KS:
        il[f"C-{K} grid"] = gl[f"C-{K}"]
    il.to_csv(os.path.join(out, "item_ll.csv")); t5.to_csv(os.path.join(out, "item_top5.csv"))

    # 95% CI: bootstrap over leakage groups, as in run_spec.py
    grp = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index").leakage_group.reindex(il.index).to_numpy()
    ug = np.unique(grp); gi = [np.where(grp == u)[0] for u in ug]; rng = np.random.default_rng(0)
    picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(5000)]

    def ci(d):
        bs = np.array([d[ix].mean() for ix in picks])
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    summ = []
    for K in KS:
        full, grid = il[f"C-{K} full fit"].to_numpy(), il[f"C-{K} grid"].to_numpy()
        d1, d2 = ci(full - il["base"].to_numpy()), ci(full - grid)
        d3 = ci(grid - il["base"].to_numpy())
        summ.append(dict(split=split, base=base, model=f"C-{K}", n=len(il), base_ll=il["base"].mean(),
                         full_fit_ll=full.mean(), grid_ll=grid.mean(), top5_full_fit=t5[f"C-{K} full fit"].mean(),
                         full_minus_base=d1[0], full_minus_base_lo=d1[1], full_minus_base_hi=d1[2],
                         grid_minus_base=d3[0], grid_minus_base_lo=d3[1], grid_minus_base_hi=d3[2],
                         full_minus_grid=d2[0], full_minus_grid_lo=d2[1], full_minus_grid_hi=d2[2]))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(summ.round(4).T.to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
