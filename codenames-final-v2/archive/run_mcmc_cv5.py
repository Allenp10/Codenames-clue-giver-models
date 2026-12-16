"""Model C (MCMC speaker) on the same 5 folds as run_team_split.py --folds 5, with top-5.

For each fold, memory q, lambda and kappa are fixed at that fold's fitted B (K = inf)
values (results/cv5/params.csv). For each K in {16, 64} the choice sensitivity (beta
factor) and the locality rho are picked on a sample of training turns, then the test
turns are scored: log-likelihood per clue and top-5 accuracy. Rows:
  C-K      best (beta factor, rho) on train
  walk-K   pure local random walk (rho = 1), beta factor picked on train

    python run_team_split.py --folds 5      # first (writes results/cv5/params.csv)
    python run_mcmc_cv5.py                  # ~30-40 min on 4 cores
    python run_mcmc_cv5.py --drop_missing_board   # after run_team_split.py --folds 5 --drop_missing_board
Writes results/cv5/mcmc_summary.csv, mcmc_item_ll.csv, mcmc_choices.csv
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

from mcmc_speaker import AssocGraph, MCMCSpeaker
from models import Item, SamplingSpeaker
from semantics import DATA, HERE, Lexicon

G = {}
KS = [16, 64]
BETA_FAC = [1.0, 1.5, 2.25]
RHOS = [0.0, 0.5, 0.8, 0.95, 1.0]
N_TRAIN = int(os.environ.get("MCMC_N_TRAIN", 150))


def base(p, bf):
    b = SamplingSpeaker(G["lex"], K=np.inf, seed_mode="both", retrieval="swow", listener="L0")
    b.p.update({k: p[k] for k in ("lam", "alpha", "omega", "kappa", "eps")}); b.p["beta"] = p["beta"] * bf
    return b


def job(arg):
    i, f = arg
    it, p = G["items"][i], G["params"][f]
    L = np.zeros((len(BETA_FAC), len(RHOS), len(KS))); T = np.zeros_like(L)
    pos = it.clue_pos[0]
    for bi, bf in enumerate(BETA_FAC):
        res = MCMCSpeaker(G["lex"], G["g"], base=base(p, bf)).forward_multi(it, KS, RHOS)
        for ri, rho in enumerate(RHOS):
            for ki, K in enumerate(KS):
                pk = np.clip(res[rho][K], 1e-300, None); pk = pk / pk.sum()
                L[bi, ri, ki] = np.log(pk[pos]); T[bi, ri, ki] = float((pk > pk[pos]).sum() < 5)
    return i, f, L, T


def main():
    mode = "board" if "--drop_missing_board" in sys.argv else "targets" if "--drop_missing" in sys.argv else ""
    out = os.path.join(HERE, "results", "cv5" + {"board": "_cleanboard", "targets": "_clean", "": ""}[mode])
    prm = pd.read_csv(os.path.join(out, "params.csv")); prm = prm[prm.model == "B-inf"].set_index("fold")
    G["params"] = {f: prm.loc[f].to_dict() for f in prm.index}
    lex = G["lex"] = Lexicon.load(space="swow"); G["g"] = AssocGraph(lex)
    has_row = np.asarray(lex.W.sum(1)).ravel() > 0
    df = pd.read_csv(os.path.join(DATA, "cultural_codes_clues.csv")); nt = df.targets.str.count(r"\|") + 1
    df = df[(nt >= 2) & (nt <= 3)]
    if "--quick" in sys.argv:
        df = df.iloc[:60]
    items, rows, cache = [], [], {}
    for r in df.itertuples():
        it = Item(targets=r.targets.split("|"), assassins=r.assassins.split("|"), bystanders=r.bystanders.split("|"), clues={str(r.clue): 1})
        if not (all(lex.has(w) for w in it.board) and all(lex.has_vector(w) for w in it.targets)):
            continue
        chk = it.board if mode == "board" else it.targets if mode == "targets" else []
        if not all(has_row[lex.idx[w]] for w in chk):
            continue
        items.append(it.prepare(lex, cache)); rows.append(r.Index)
    G["items"] = items; n = len(items); nf = len(G["params"])
    perm = np.random.default_rng(42).permutation(n)          # same folds as run_team_split.py
    fold_of = np.empty(n, int); fold_of[perm] = np.arange(n) % nf
    sc = np.array([len(it.clue_pos) > 0 for it in items])
    rng = np.random.default_rng(1); jobs = []
    for f in range(nf):
        te = np.where((fold_of == f) & sc)[0]; tr = np.where((fold_of != f) & sc)[0]
        tr = rng.choice(tr, min(N_TRAIN, len(tr)), replace=False)
        jobs += [(int(i), f) for i in np.concatenate([te, tr])]
    print(f"{len(jobs)} item evaluations", flush=True)
    R = {}
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for k, (i, f, L, T) in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            R[(i, f)] = (L, T)
            if k % 200 == 0:
                print(k, flush=True)
    recs, choices = [], []
    for f in range(nf):
        te = [i for (i, ff) in R if ff == f and fold_of[i] == f]; tr = [i for (i, ff) in R if ff == f and fold_of[i] != f]
        Ltr = np.mean([R[(i, f)][0] for i in tr], axis=0)
        for ki, K in enumerate(KS):
            bi, ri = np.unravel_index(np.argmax(Ltr[:, :, ki]), Ltr[:, :, ki].shape)
            bw = int(np.argmax(Ltr[:, len(RHOS) - 1, ki]))
            choices.append(dict(fold=f, K=K, beta_factor=BETA_FAC[bi], rho=RHOS[ri], walk_beta_factor=BETA_FAC[bw]))
            for i in te:
                L, T = R[(i, f)]
                recs.append(dict(row=rows[i], fold=f, model=f"C-{K}", ll=L[bi, ri, ki], top5=T[bi, ri, ki]))
                recs.append(dict(row=rows[i], fold=f, model=f"walk-{K}", ll=L[bw, -1, ki], top5=T[bw, -1, ki]))
    il = pd.DataFrame(recs); il.to_csv(os.path.join(out, "mcmc_item_ll.csv"), index=False)
    pd.DataFrame(choices).to_csv(os.path.join(out, "mcmc_choices.csv"), index=False)
    ref = pd.read_csv(os.path.join(out, "item_ll.csv"), index_col=0)["B-inf"]
    piv = il.pivot(index="row", columns="model", values="ll"); t5 = il.pivot(index="row", columns="model", values="top5")
    r = ref.reindex(piv.index); rg = np.random.default_rng(0); idx = rg.integers(0, len(piv), (5000, len(piv))); summ = []
    for m in piv.columns:
        d = (piv[m] - r).to_numpy(); bs = d[idx].mean(1)
        summ.append(dict(model=m, ll_per_clue=piv[m].mean(), top5=t5[m].mean(), diff_vs_B_inf=d.mean(),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n_test_clues=len(piv)))
    summ = pd.DataFrame(summ).sort_values("ll_per_clue", ascending=False)
    if "--quick" not in sys.argv:
        summ.to_csv(os.path.join(out, "mcmc_summary.csv"), index=False)
    print(pd.DataFrame(choices).to_string(index=False)); print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
