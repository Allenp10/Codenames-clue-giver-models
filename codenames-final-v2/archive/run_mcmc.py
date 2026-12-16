"""Exploratory comparison: independent sampling (B) vs MCMC local search (C).

Controlled design. For each train/test split:
  1. fit B at K = ∞ (seed_mode='both') on the training items with models.fit;
     this fixes the memory q(c|T) (alpha, omega, eps), lambda and kappa.
     B(K=∞) and C(K=∞) are the same distribution π ∝ q · exp(βU).
  2. For finite K, both B_K and C_K re-fit ONLY β (C also ρ, the share of
     local moves), chosen on training items over a grid; scored on test items.
  3. Signatures on test items: SWOW hop distance from clue to targets vs K;
     on Connector, expected number of candidates until a good-enough clue
     (RT proxy) vs human median clue RT.

    python run_mcmc.py --quick       # ~20-30 min on 4 cores
Writes results/mcmc_explore/*.  Does not touch any other results.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from datasets import connector_items
from mcmc_speaker import AssocGraph, MCMCSpeaker
from models import Item, SamplingSpeaker, fit, utility
from run_cv import connector_folds
from semantics import DATA, HERE, Lexicon

OUT = os.path.join(HERE, "results", "mcmc_explore")
KS = [1, 2, 4, 8, 16, 32, 64]
RHOS = [0.0, 0.5, 0.8, 0.95, 1.0]
BETA_FAC = np.exp(np.linspace(np.log(0.25), np.log(8.0), 14))
G = {}


def cc_multitarget_items(lex, n_items=600, seed=1):
    """Cultural Codes rows with 2-3 targets (1-target rows dropped)."""
    df = pd.read_csv(os.path.join(DATA, "cultural_codes_clues.csv"))
    df["n_targets"] = df.targets.str.count(r"\|") + 1
    df = df[(df.n_targets >= 2) & (df.n_targets <= 3)]
    print(f"[cc] {len(df)} rows with 2-3 targets")
    if n_items and n_items < len(df):
        df = df.sample(n_items, random_state=seed)
    items, cache = [], {}
    for r in df.itertuples():
        it = Item(targets=r.targets.split("|"), assassins=r.assassins.split("|"),
                  bystanders=r.bystanders.split("|"), clues={r.clue: 1},
                  meta=dict(n_targets=r.n_targets))
        if all(lex.has(w) for w in it.board) and all(lex.has_vector(w) for w in it.targets):
            items.append(it.prepare(lex, cache))
    return items


def base_model(lex, p):
    b = SamplingSpeaker(lex, K=np.inf, seed_mode="both", retrieval="swow", listener="L0")
    b.p.update(p)
    return b


def ll_item(args):
    """Log-lik of one item's human clues for every (β, ρ, K) for C and (β, K) for B."""
    i, p = args
    lex, g, it = G["lex"], G["g"], G["items"][i]
    if not len(it.clue_pos):
        return i, None, None
    LC = np.zeros((len(BETA_FAC), len(RHOS), len(KS)))
    LB = np.zeros((len(BETA_FAC), len(KS)))
    for bi, f in enumerate(BETA_FAC):
        pp = dict(p, beta=p["beta"] * f)
        b = base_model(lex, pp)
        m = MCMCSpeaker(lex, g, base=b)
        res = m.forward_multi(it, KS, RHOS)
        for ri, rho in enumerate(RHOS):
            for ki, K in enumerate(KS):
                pk = np.clip(res[rho][K], 1e-300, None); pk = pk / pk.sum()
                LC[bi, ri, ki] = float(it.clue_w @ np.log(pk[it.clue_pos]))
        for ki, K in enumerate(KS):
            b.K = K
            LB[bi, ki] = float(it.clue_w @ b.logp(it)[it.clue_pos])
    return i, LC, LB


def binf_ll(items, p):
    b = base_model(G["lex"], p)
    return sum(float(it.clue_w @ b.logp(it)[it.clue_pos]) for it in items if len(it.clue_pos))


def signatures(item_ids, p, choice, pool):
    """Expected hop distance (mean / max over targets) for human vs models."""
    jobs = [(i, p, choice) for i in item_ids]
    rows = [r for r in pool.imap_unordered(sig_item, jobs, chunksize=4) if r]
    return [x for r in rows for x in r]


def sig_item(args):
    i, p, choice = args
    lex, g, it = G["lex"], G["g"], G["items"][i]
    if not len(it.clue_pos):
        return None
    H = g.hops_from(lex.ids(it.targets))[:, it.cand]          # (T, C)
    H = np.where(np.isfinite(H), H, 8.0)
    dmean, dmax = H.mean(0), H.max(0)
    w = it.clue_w / it.clue_w.sum()
    out = [dict(item=i, model="human", K=np.nan, hop_mean=float(w @ dmean[it.clue_pos]),
                hop_max=float(w @ dmax[it.clue_pos]), n=float(it.clue_w.sum()))]
    for (mod, K), (bf, rho) in choice.items():
        pp = dict(p, beta=p["beta"] * bf)
        b = base_model(lex, pp)
        if mod == "B":
            b.K = K
            pr = np.exp(b.logp(it))
        else:
            m = MCMCSpeaker(lex, g, base=b, rho=rho)
            pr = m.forward(it, [K])[K]; pr = pr / pr.sum()
        out.append(dict(item=i, model=mod, K=K, hop_mean=float(pr @ dmean), hop_max=float(pr @ dmax),
                        n=float(it.clue_w.sum())))
    return out


def rt_item(args):
    """Expected #candidates until the speaker sits on a 'good enough' clue
    (U within delta nats of the item's best U), for B and C."""
    i, p, bfB, bfC, rho, deltas = args
    lex, g, it = G["lex"], G["g"], G["items"][i]
    U = utility(it, p["lam"], p["kappa"], "L0")
    out = dict(item=i, median_rt=it.meta["median_rt"], level=it.meta["level"], maxU=float(U.max()))
    bB = base_model(lex, dict(p, beta=p["beta"] * bfB))
    q = np.exp(bB.log_q(it)); q /= q.sum()
    m = MCMCSpeaker(lex, g, base=base_model(lex, dict(p, beta=p["beta"] * bfC)), rho=rho)
    for d in deltas:
        mask = U >= U.max() - d
        out[f"B_steps_d{d}"] = 1.0 / max(float(q[mask].sum()), 1e-12)
        out[f"C_steps_d{d}"] = m.expected_steps(it, mask, k_max=400)
        out[f"qH_d{d}"] = float(q[mask].sum())
    return out


def run_split(name, train, test, fixed, free, pool, maxiter):
    t0 = time.time()
    b = base_model(G["lex"], fixed)
    fit(b, train, free, maxiter=maxiter)
    p = dict(b.p)
    print(f"[{name}] B∞ fit {time.time() - t0:.0f}s: " + ", ".join(f"{k}={v:.3g}" for k, v in p.items()), flush=True)
    idx = {id(it): j for j, it in enumerate(G["items"])}
    tr = [idx[id(it)] for it in train]; te = [idx[id(it)] for it in test]
    t0 = time.time()
    res = {i: (LC, LB) for i, LC, LB in pool.imap_unordered(ll_item, [(i, p) for i in tr + te], chunksize=2)
           if LC is not None}
    print(f"[{name}] grid sweep {time.time() - t0:.0f}s", flush=True)
    LCtr = sum(res[i][0] for i in tr if i in res); LBtr = sum(res[i][1] for i in tr if i in res)
    LCte = sum(res[i][0] for i in te if i in res); LBte = sum(res[i][1] for i in te if i in res)
    ntr = sum(G["items"][i].clue_w.sum() for i in tr if i in res)
    nte = sum(G["items"][i].clue_w.sum() for i in te if i in res)
    rows, choice = [], {}
    inf_te = binf_ll(test, p)
    rows.append(dict(split=name, model="B=C", K=np.inf, rho=np.nan, beta=p["beta"],
                     test_ll_per_clue=inf_te / nte, train_ll_per_clue=np.nan, n_test=nte))
    for ki, K in enumerate(KS):
        bi = int(np.argmax(LBtr[:, ki]))
        rows.append(dict(split=name, model="B", K=K, rho=np.nan, beta=p["beta"] * BETA_FAC[bi],
                         test_ll_per_clue=LBte[bi, ki] / nte, train_ll_per_clue=LBtr[bi, ki] / ntr,
                         n_test=nte, beta_at_edge=bi in (0, len(BETA_FAC) - 1)))
        choice[("B", K)] = (BETA_FAC[bi], np.nan)
        # C: best β for each ρ (profile), then best (β, ρ) jointly
        for ri, rho in enumerate(RHOS):
            bj = int(np.argmax(LCtr[:, ri, ki]))
            rows.append(dict(split=name, model=f"C rho={rho}", K=K, rho=rho, beta=p["beta"] * BETA_FAC[bj],
                             test_ll_per_clue=LCte[bj, ri, ki] / nte, train_ll_per_clue=LCtr[bj, ri, ki] / ntr,
                             n_test=nte, beta_at_edge=bj in (0, len(BETA_FAC) - 1)))
        bj, rj = np.unravel_index(np.argmax(LCtr[:, :, ki]), LCtr[:, :, ki].shape)
        rows.append(dict(split=name, model="C best-rho", K=K, rho=RHOS[rj], beta=p["beta"] * BETA_FAC[bj],
                         test_ll_per_clue=LCte[bj, rj, ki] / nte, train_ll_per_clue=LCtr[bj, rj, ki] / ntr,
                         n_test=nte, beta_at_edge=bj in (0, len(BETA_FAC) - 1)))
        choice[("C", K)] = (BETA_FAC[bj], RHOS[rj])
        bj1 = int(np.argmax(LCtr[:, -1, ki]))
        choice[("C1", K)] = (BETA_FAC[bj1], 1.0)
    return rows, choice, p, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="cultural_codes,connector")
    ap.add_argument("--n_cc", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    maxiter = 80 if args.quick else 200
    lex = Lexicon.load(space="swow")
    G["lex"], G["g"] = lex, AssocGraph(lex)
    rows, sig_rows, rt_rows, fits = [], [], [], {}
    for d in args.datasets.split(","):
        if d == "cultural_codes":
            its = cc_multitarget_items(lex, n_items=args.n_cc)
            splits = [(its[:len(its) // 2], its[len(its) // 2:])]
            fixed = dict(lam=5.6, beta=1.4, alpha=15.0, omega=0.0, eps=0.25, kappa=0.6)
            free = ("beta", "alpha", "omega", "eps", "kappa")
        else:
            its = connector_items(lex)
            splits = connector_folds(its, k=3 if args.quick else 5)
            fixed = dict(lam=8.0, beta=1.0, alpha=8.0, omega=0.5, eps=0.3, kappa=0.0)
            free = ("lam", "beta", "alpha", "omega", "eps")
        G["items"] = its
        print(f"[{d}] {len(its)} items, {len(splits)} split(s)", flush=True)
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            for f, (tr, te) in enumerate(splits):
                name = f"{d}/{f}"
                r, choice, p, te_idx = run_split(name, tr, te, fixed, free, pool, maxiter)
                for x in r:
                    x["dataset"] = d
                rows += r
                fits[name] = dict(p=p, choice={f"{k[0]}{k[1]}": [float(v[0]), float(v[1])] for k, v in choice.items()})
                sig_choice = {k: v for k, v in choice.items() if k[1] in (1, 4, 16, 64)}
                sig_choice[("B", np.inf)] = (1.0, np.nan)
                for s in signatures(te_idx, p, sig_choice, pool):
                    s.update(dataset=d, split=name); sig_rows.append(s)
                if d == "connector":
                    bfB, _ = choice[("B", 16)]; bfC, rho = choice[("C", 16)]
                    for x in pool.imap_unordered(rt_item, [(i, p, bfB, bfC, rho, (1, 2, 3)) for i in te_idx]):
                        x.update(split=name, rho=rho); rt_rows.append(x)
                pd.DataFrame(rows).to_csv(os.path.join(OUT, "heldout_by_split.csv"), index=False)
                pd.DataFrame(sig_rows).to_csv(os.path.join(OUT, "signatures_items.csv"), index=False)
                json.dump(fits, open(os.path.join(OUT, "fits.json"), "w"), indent=1, default=float)
        if rt_rows:
            pd.DataFrame(rt_rows).to_csv(os.path.join(OUT, "connector_rt.csv"), index=False)
    summarise()


def summarise():
    df = pd.read_csv(os.path.join(OUT, "heldout_by_split.csv"))
    df["test_ll"] = df.test_ll_per_clue * df.n_test
    s = df.groupby(["dataset", "model", "K"], dropna=False).agg(
        test_ll=("test_ll", "sum"), n=("n_test", "sum"), rho=("rho", "mean"), beta=("beta", "mean")).reset_index()
    s["test_ll_per_clue"] = s.test_ll / s.n
    s.drop(columns="test_ll").to_csv(os.path.join(OUT, "heldout_summary.csv"), index=False)
    print(s.pivot_table(index=["dataset", "model"], columns="K", values="test_ll_per_clue").round(3).to_string())


if __name__ == "__main__":
    main()
