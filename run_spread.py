"""Control for Model C: is MCMC's edge search dynamics, or just a richer memory?

B-spread = Model B whose memory q(c | T) can also reach the associations the
MCMC chain reaches with local moves:
    q_mem(c | t) = w0 SWOW(t -> c)          (B's original: forward associates)
                 + w1 G(t -> c)             (1 step on the symmetrised graph C walks on)
                 + w2 G²(t -> c)            (2 steps: associates of associates)
w = softmax(0, g1, g2), fitted. Everything else is B (same ε vector mix,
same 'both' compound-cue seeding, same utility). If B-spread at K = ∞ matches
C at K = 32/64, C's gain is about what is in memory, not the order of search.

Same items, splits and fitted B∞ / C settings as run_mcmc.py
(reads results/mcmc_explore/fits.json). Writes results/mcmc_explore/spread_*.

    python run_spread.py --datasets cultural_codes
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
from scipy import sparse

from datasets import connector_items
from mcmc_speaker import AssocGraph, MCMCSpeaker
from models import SamplingSpeaker, fit, logsumexp
from paired_mcmc import boot
from run_cv import connector_folds
from run_mcmc import BETA_FAC, OUT, base_model, cc_multitarget_items
from semantics import Lexicon

G = {}
KS_B = [4, 16, 64]


class SpreadSpeaker(SamplingSpeaker):
    """Model B with a 0/1/2-step associative memory (see module docstring)."""
    param_names = SamplingSpeaker.param_names + ("g1", "g2")

    def __init__(self, lex, Gmat, G2rows=None, **kw):
        g1, g2 = kw.pop("g1", -1.0), kw.pop("g2", -1.0)
        super().__init__(lex, **kw)
        self.p.update(g1=g1, g2=g2)
        self.Gmat = Gmat

    def weights(self):
        z = np.array([0.0, self.p["g1"], self.p["g2"]])
        z = np.exp(z - z.max())
        return z / z.sum()

    def _rows(self, item):
        if getattr(item, "_G1", None) is None:
            t = self.lex.ids(item.targets)
            R1 = self.Gmat[t]
            R2 = R1 @ self.Gmat
            out = []
            for R in (R1, R2):
                M = np.asarray(R[:, item.cand].todense())
                tot = M.sum(1, keepdims=True)
                out.append(np.where(tot > 0, M / np.maximum(tot, 1e-300), np.nan))
            item._G1, item._G2 = out
        return item._G1, item._G2

    def log_q(self, item):
        p, n = self.p, len(item.targets)
        logits = p["alpha"] * item.S_vec[:, :n] + p["omega"] * self.lex.logfreq[item.cand][:, None]
        logits = logits - logits.max(axis=0, keepdims=True)
        q = np.exp(logits); q /= q.sum(axis=0, keepdims=True)
        if item.Wq is not None:
            G1, G2 = self._rows(item)
            w = self.weights()
            Wt, G1t, G2t = item.Wq.T, G1.T, G2.T
            has = ~np.isnan(Wt[0]) & ~np.isnan(G1t[0])
            mem = w[0] * Wt[:, has] + w[1] * G1t[:, has] + w[2] * G2t[:, has]
            q[:, has] = (1 - p["eps"]) * mem + p["eps"] * q[:, has]
        if self.seed_mode == "both" and n > 1:
            lq = np.log(np.clip(q, 1e-300, None)).mean(axis=1)
            return lq - logsumexp(lq)
        return np.log(q.mean(axis=1) + 1e-300)


def spread_model(p, K=np.inf):
    return SpreadSpeaker(G["lex"], G["Gmat"], K=K, seed_mode="both", retrieval="swow", listener="L0", **p)


def item_job(args):
    i, p_base, choice, p_spread, betas_spread = args
    it, lex, g = G["items"][i], G["lex"], G["g"]
    o = {}
    o["B_inf"] = float(it.clue_w @ base_model(lex, p_base).logp(it)[it.clue_pos])
    for K in (16, 32, 64):
        bf, rho = choice[f"C{K}"]
        pk = MCMCSpeaker(lex, g, base=base_model(lex, dict(p_base, beta=p_base["beta"] * bf)), rho=rho).forward(it, [K])[K]
        o[f"C{K}"] = float(it.clue_w @ np.log(np.clip(pk, 1e-300, None) / pk.sum())[it.clue_pos])
        bf, _ = choice[f"B{K}"]
        b = base_model(lex, dict(p_base, beta=p_base["beta"] * bf)); b.K = K
        o[f"B{K}"] = float(it.clue_w @ b.logp(it)[it.clue_pos])
    o["S_inf"] = float(it.clue_w @ spread_model(p_spread).logp(it)[it.clue_pos])
    for K in KS_B:
        for bi, f in enumerate(betas_spread):
            m = spread_model(dict(p_spread, beta=p_spread["beta"] * f), K=K)
            o[f"S{K}_b{bi}"] = float(it.clue_w @ m.logp(it)[it.clue_pos])
    return i, o, float(it.clue_w.sum())


def warm(i):
    it = G["items"][i]
    SpreadSpeaker(G["lex"], G["Gmat"])._rows(it)
    return i, it._G1, it._G2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cultural_codes,connector")
    ap.add_argument("--maxiter", type=int, default=150)
    args = ap.parse_args()
    fits = json.load(open(os.path.join(OUT, "fits.json")))
    lex = Lexicon.load(space="swow")
    g = AssocGraph(lex)
    G["lex"], G["g"] = lex, g
    G["Gmat"] = sparse.csr_matrix((g.G, g.col, g.A.indptr), shape=(g.n, g.n))
    rows, fitrows = [], []
    for d in args.datasets.split(","):
        if d == "cultural_codes":
            its = cc_multitarget_items(lex, n_items=600)
            splits = [(its[:len(its) // 2], its[len(its) // 2:])]
            free = ("beta", "alpha", "omega", "eps", "kappa", "g1", "g2")
        else:
            its = connector_items(lex); splits = connector_folds(its, k=3)
            free = ("lam", "beta", "alpha", "omega", "eps", "g1", "g2")
        G["items"] = its
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            for i, a, b in pool.imap_unordered(warm, range(len(its)), chunksize=8):
                its[i]._G1, its[i]._G2 = a, b
        idx = {id(it): j for j, it in enumerate(its)}
        res = []
        for f, (tr, te) in enumerate(splits):
            name = f"{d}/{f}"
            fz = fits[name]
            m = spread_model(dict(fz["p"], g1=-1.0, g2=-1.0))
            t0 = time.time()
            nll = fit(m, tr, free, maxiter=args.maxiter)
            ps = dict(m.p)
            w = m.weights()
            print(f"[{name}] B-spread∞ fit {time.time() - t0:.0f}s, train nll {nll:.1f}; weights "
                  f"fwd/1-step/2-step = {w.round(3)}; " + ", ".join(f"{k}={v:.3g}" for k, v in ps.items()), flush=True)
            fitrows.append(dict(split=name, train_nll=nll, w_fwd=w[0], w_1step=w[1], w_2step=w[2], **ps))
            betas = BETA_FAC[::2]
            jobs = [(idx[id(it)], fz["p"], fz["choice"], ps, betas) for it in tr + te if len(it.clue_pos)]
            with mp.get_context("fork").Pool(os.cpu_count()) as pool:
                out = pool.map(item_job, jobs, chunksize=2)
            te_ids = {idx[id(it)] for it in te}
            L = pd.DataFrame([o for _, o, _ in out]); L["n"] = [n for *_, n in out]
            L["test"] = [i in te_ids for i, _, _ in out]
            for K in KS_B:      # choose β for B-spread_K on train
                cols = [f"S{K}_b{bi}" for bi in range(len(betas))]
                best = int(np.argmax(L.loc[~L.test, cols].sum().to_numpy()))
                L[f"S{K}"] = L[cols[best]]
            res.append(L[L.test])
        T = pd.concat(res)
        T.to_csv(os.path.join(OUT, f"spread_items_{d}.csv"), index=False)
        n = T.n.to_numpy()
        for col in ["B_inf", "S_inf"] + [f"B{K}" for K in (16, 32, 64)] + [f"C{K}" for K in (16, 32, 64)] + [f"S{K}" for K in KS_B]:
            rows.append(dict(dataset=d, comparison=col, mean_per_clue=T[col].sum() / n.sum(), ci_lo=np.nan, ci_hi=np.nan))
        for a, b in [("S_inf", "B_inf"), ("C64", "B_inf"), ("C64", "S_inf"), ("C32", "S_inf"),
                     ("C16", "S_inf"), ("S64", "B64"), ("C64", "S64"), ("S16", "B16"), ("C16", "S16")]:
            m_, lo, hi = boot((T[a] - T[b]).to_numpy(), n)
            rows.append(dict(dataset=d, comparison=f"{a} - {b}", mean_per_clue=m_, ci_lo=lo, ci_hi=hi))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "spread_summary.csv"), index=False)
        pd.DataFrame(fitrows).to_csv(os.path.join(OUT, "spread_fits.csv"), index=False)
        print(pd.DataFrame([r for r in rows if r["dataset"] == d]).round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
