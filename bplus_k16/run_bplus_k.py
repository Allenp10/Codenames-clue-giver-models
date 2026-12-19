"""B+ (RichSpeaker, rich:back+two) with a finite number of sampled candidates.
B+ with K = 16 is the final model of the paper.

run_spec.py --final scores B+ in its K = infinity closed form, P(c) ∝ q(c) exp(beta U(c)).
Here the same memory q (forward + backward + two-step SWOW, geometric mean over
targets) and the same utility are put through the generate-and-test speaker of
models.SamplingSpeaker:
    K = 16 : sample 16 candidates from q, choose one with prob ∝ exp(beta U)
             (marginal probability by Monte Carlo with common random numbers,
             exactly as for B-16 in the final table)
    K = 1  : P(c) = q(c)  (memory only; beta, kappa and lambda drop out)

Data, folds, leakage groups and evaluation are those of `run_spec.py --final`
(673 turns, cv5 = 568 scored clues, official team split = 100). Fits are train-only.
Optimiser: models.fit (Nelder-Mead), 250 iterations then a restart of 100 from the
optimum (the budget B+ got in the final run). Each fit is started twice, from the
make_rich defaults and from that fold's B+ (K = inf) optimum read from
results/spec_<split>_final/params.csv (also train-only); the start with the lower
train NLL is kept.

    python bplus_k16/run_bplus_k.py --split cv5
    python bplus_k16/run_bplus_k.py --split team
Writes results/bplus_k16_2026-12-15/<split>/{params.csv, item_ll.csv, item_top5.csv, summary.csv,
contrasts.csv}. Jobs are cached in <out>/jobs so a killed run resumes. Final results
folders are only read, never written.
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
import explore_memory as em                      # noqa: E402
from models import SamplingSpeaker, fit           # noqa: E402
from run_spec import build_items, score, splits   # noqa: E402
from semantics import DATA, HERE, Lexicon         # noqa: E402

VARIANT = "back+two"
FINAL_COL = "rich:" + VARIANT
G = {}


class RichK(em.RichSpeaker):
    """RichSpeaker memory and utility, generate-and-test choice with K candidates."""

    def __init__(self, lex, K, **kw):
        super().__init__(lex, **kw)
        self.K = K

    def logp(self, item):
        if not np.isfinite(self.K):
            return em.RichSpeaker.logp(self, item)
        return SamplingSpeaker.logp(self, item)       # uses self.log_q (rich memory); K = 1 -> log q


def make(K):
    m, free = em.make_rich(VARIANT, G["lex"])
    r = RichK(G["lex"], K, umode=m.umode)
    r.p = dict(m.p)
    if K == 1:
        free = [k for k in free if k not in ("beta", "kappa")]
    return r, free


def final_start(f):
    prm = pd.read_csv(os.path.join(G["final"], "params.csv"))
    row = prm[(prm.model == FINAL_COL) & (prm.fold == f)].iloc[0]
    return {k: float(row[k]) for k in ("beta", "alpha", "omega", "eps", "kappa", "gb", "g2", "lam")}


def job(arg):
    name, f, start = arg
    path = os.path.join(G["out"], "jobs", f"{name}_{f}_{start}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    t0 = time.time()
    K = {"B+16": 16, "B+1": 1, "B+inf": np.inf}[name]
    te = G["tests"][f]
    train = [it for it, t in zip(G["items"], te) if not t]
    test = [it for it, t in zip(G["items"], te) if t]
    m, free = make(K)
    if start == "final":
        m.p.update(final_start(f))
    if name == "B+inf" and start == "check":            # reproduce the final B+ column, no refit
        m.p.update(final_start(f)); nll1 = nll = np.nan; m.fit_info = {}
    else:
        nll1 = fit(m, train, free, maxiter=G["iters"][0])
        nll = fit(m, train, free, maxiter=G["iters"][1])
    p = {k: m.p[k] for k in free}
    if K != 1:
        p["lam"] = m.p["lam"]
    z = np.array([0.0, m.p["gb"], m.p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
    p.update(w_fwd=w[0], w_back=w[1], w_two=w[2], nll_first=nll1, **m.fit_info)
    res = [score(m.logp(it), it) if len(it.clue_pos) else (np.nan, np.nan) for it in test]
    out = (name, f, start, p, nll, res, time.time() - t0)
    pickle.dump(out, open(path, "wb"))
    return out


def boot_ci(d, picks):
    bs = np.array([d[ix].mean() for ix in picks])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), float((d > 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="cv5", help="cv5 | team")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 folds' worth of tiny fits")
    a = ap.parse_args()
    SamplingSpeaker.fallback = "swow"                   # = run_spec.py --final
    G["final"] = os.path.join(HERE, "results", f"spec_{a.split}_final")
    G["out"] = out = os.path.join(HERE, "results", "bplus_k16_2026-12-15", a.split + ("_quick" if a.quick else ""))
    os.makedirs(os.path.join(out, "jobs"), exist_ok=True)
    G["iters"] = (5, 3) if a.quick else (250, 100)
    lex = G["lex"] = Lexicon.load(space="swow", casefold=True)
    items, rows, log = build_items(lex, "drop", full_board=True)
    em.add_memory_rows(items, lex)
    G["items"] = items
    G["tests"] = tests = splits(rows, a.split)
    sc = np.array([len(it.clue_pos) > 0 for it in items])
    print("[data]", log, flush=True)
    nf = 1 if a.quick else len(tests)
    jobs = [("B+inf", f, "check") for f in range(nf)]
    jobs += [(n, f, s) for n in ("B+16", "B+1") for f in range(nf) for s in ("final", "default")]
    R = {}
    with mp.get_context("fork").Pool(min(os.cpu_count(), len(jobs))) as pool:
        for name, f, start, p, nll, res, secs in pool.imap_unordered(job, jobs):
            R[(name, f, start)] = (p, nll, res)
            print(f"  {name:6s} fold {f} start {start:7s}: train NLL {nll:.2f}  test LL/clue "
                  f"{np.nanmean([r[0] for r in res]):.3f} ({secs:.0f}s)", flush=True)

    LL, T5, prm = {}, {}, []
    for name in ("B+inf", "B+16", "B+1"):
        for f in range(nf):
            cands = {s: R[k] for (n, ff, s), k in zip(R, R) if n == name and ff == f}
            s_best = min(cands, key=lambda s: cands[s][1] if np.isfinite(cands[s][1]) else 0)
            for s, (p, nll, _) in cands.items():
                prm.append(dict(model=name, fold=f, start=s, kept=(s == s_best), train_nll=nll, **p))
            idx = np.where(tests[f])[0]
            for i, (ll, t5) in zip(idx, cands[s_best][2]):
                LL[(name, i)], T5[(name, i)] = ll, t5
    pd.DataFrame(prm).to_csv(os.path.join(out, "params.csv"), index=False)
    if a.quick:
        print("quick run done"); return

    test_idx = np.where(np.any(tests, axis=0) & sc)[0]
    names = ["B+inf", "B+16", "B+1"]
    il = pd.DataFrame({n: [LL[(n, i)] for i in test_idx] for n in names}, index=rows[test_idx])
    t5 = pd.DataFrame({n: [T5[(n, i)] for i in test_idx] for n in names}, index=rows[test_idx])
    il.index.name = t5.index.name = "csv_row"
    fin_ll = pd.read_csv(os.path.join(G["final"], "item_ll.csv"), index_col="csv_row")
    fin_t5 = pd.read_csv(os.path.join(G["final"], "item_top5.csv"), index_col=0)
    assert list(fin_ll.index) == list(il.index), "test clues differ from the final run"
    gap = float(np.abs(il["B+inf"] - fin_ll[FINAL_COL]).max())
    print(f"[check] B+inf recomputed vs final item_ll: max |diff| = {gap:.2e}")
    for col, nm in ((FINAL_COL, "B+inf (final)"), ("B-inf", "B-inf (final)"), ("B-16", "B-16 (final)"), ("B-1", "B-1 (final)")):
        il[nm], t5[nm] = fin_ll[col], fin_t5[col]
    il = il.drop(columns="B+inf"); t5 = t5.drop(columns="B+inf")
    il.to_csv(os.path.join(out, "item_ll.csv")); t5.to_csv(os.path.join(out, "item_top5.csv"))

    grp = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index") \
        .leakage_group.reindex(il.index).to_numpy()
    ug = np.unique(grp); gi = [np.where(grp == u)[0] for u in ug]; rng = np.random.default_rng(0)
    picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(5000)]
    summ = [dict(model=n, ll_per_clue=il[n].mean(), top5=t5[n].mean(), n_test_clues=len(il)) for n in il.columns]
    pd.DataFrame(summ).sort_values("ll_per_clue", ascending=False).to_csv(os.path.join(out, "summary.csv"), index=False)
    con = []
    for x, y in (("B+16", "B+inf (final)"), ("B+16", "B-inf (final)"), ("B+16", "B-16 (final)"),
                 ("B+1", "B+inf (final)"), ("B+1", "B-1 (final)"), ("B+16", "B+1")):
        m_, lo, hi, win = boot_ci((il[x] - il[y]).to_numpy(), picks)
        con.append(dict(contrast=f"{x} minus {y}", diff=m_, ci_lo=lo, ci_hi=hi, win_rate=win))
    con = pd.DataFrame(con)
    con.to_csv(os.path.join(out, "contrasts.csv"), index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False)); print(con.round(3).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
