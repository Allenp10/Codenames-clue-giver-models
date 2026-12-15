"""AIC / BIC for every model of the final table, plus extra held-out metrics.

Analysis only. Nothing in the final pipeline or in results/spec_*_final or
results/connector_final_* is changed; this script only reads them.

In-sample part (AIC, BIC): every model is fitted ONCE on ALL scorable clues
(Cultural Codes: 568; Connector strict: 1,770) with the final configuration
(case-folded SWOW, all-SWOW memory, complete board, lambda fixed at 5.6), using the
same optimiser calls as the final run, then restarted until the NLL stops improving.
    AIC = 2 NLL + 2 k          BIC = 2 NLL + k ln n
k counts only parameters that were free in the fit (see K_NOTE below).

Held-out part (no refits): the fold-wise parameters cached by the final run are loaded,
the test predictions are rebuilt, checked against the saved item_ll.csv, and the rank of
the human clue is added (top-1/5/10, median rank).

    python aic_bic/run_aic_bic.py --data cc          # ~30 min on 4 cores, resumable
    python aic_bic/run_aic_bic.py --data connector   # ~10 min on 4 cores, resumable
Writes aic_bic/results_<data>/{table.csv, insample_items.csv, heldout_items.csv, params.csv, jobs/}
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "connector_final"))

import baselines_kh as kh                                   # noqa: E402
import explore_memory as em                                 # noqa: E402
import run_spec as rs                                       # noqa: E402
from mcmc_speaker import AssocGraph, MCMCSpeaker            # noqa: E402
from models import SamplingSpeaker, fit, neg_loglik         # noqa: E402
from run_team_split import make                             # noqa: E402
from semantics import DATA, Lexicon                         # noqa: E402

G = {}
BPLUS, BPLUS_NB, BPM = "rich:back+two", "rich:nb-back+two", "rich:back+two+pm"
FIT_MODELS = [BPLUS, BPM, BPLUS_NB, "B-16", "B-inf", "A", "no-board", "B-1", "K&H", "K&H-shared", "uniform"]
MC_KS, MC_BF, MC_RHO = rs.MC_KS, rs.MC_BF, rs.MC_RHO
LABEL = {BPLUS: "B+", BPLUS_NB: "B+ no-board", BPM: "B+ power-mean", "B-inf": "B-inf"}
K_NOTE = {
    "uniform": "none",
    "A": "beta, omega, kappa",
    "B-1": "alpha, omega, eps",
    "no-board": "beta, alpha, omega, eps",
    "B-inf": "beta, alpha, omega, eps, kappa",
    "B-16": "beta, alpha, omega, eps, kappa (K=16 is a fixed setting)",
    BPLUS: "beta, alpha, omega, eps, kappa, back weight, two-step weight",
    BPLUS_NB: "beta, alpha, omega, eps, back weight, two-step weight",
    BPM: "B+ parameters + power-mean exponent",
    "K&H": "alpha, w, budget (grid); guesser alpha 50 fixed",
    "K&H-shared": "alpha, w, budget (grid); guesser alpha 50 fixed",
}


# ------------------------------------------------------------------ data
def setup(data):
    SamplingSpeaker.fallback = "swow"
    lex = G["lex"] = rs.G["lex"] = em.G["lex"] = Lexicon.load(space="swow", casefold=True)
    if data == "cc":
        items, rows, log = rs.build_items(lex, "drop", True)
        tests = rs.splits(rows, "cv5")
        tab = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index")
        G["group"] = tab.leakage_group.reindex(rows).to_numpy()
        G["ids"] = [str(r) for r in rows]
        G["final"] = os.path.join(ROOT, "results", "spec_cv5_final")
    else:
        import run_connector_final as rcf
        G["rcf"] = rcf; rcf.G["lex"] = lex
        kh.CACHE = os.path.join(ROOT, "connector_final", "kh_cache")
        items, log = rcf.build_items(lex, "strict")
        tests = rcf.splits(items)
        G["group"] = np.array([it.meta["board"] for it in items])
        G["ids"] = [it.meta["pair"] for it in items]
        G["final"] = os.path.join(ROOT, "results", "connector_final_strict")
    targets = sorted(set(w for it in items for w in it.targets))
    counts, wv = kh.walk_counts(targets), kh.walk_vocab()

    class _Shared:
        def sim01(self, x, y):
            return (lex.sim(lex.ids(x), lex.ids(y)).astype(np.float64) + 1.0) / 2.0
    kh.KHSpeaker.prepare(items, lex, _Shared(), counts, wv)
    for it in items:
        it.kh_L0_shared, it.kh_L0 = it.kh_L0, None
    kh.KHSpeaker.prepare(items, lex, kh.KHEmbeddings(), counts, wv)
    for it in items:
        it.kh_L0_own = it.kh_L0
    em.add_memory_rows(items, lex)
    G.update(items=items, tests=tests, data=data, log=log)
    return items, tests


def build(name):
    """Model at its starting values and the list of free parameters, exactly as in the final runs."""
    lex = G["lex"]
    if name.startswith("K&H"):
        for it in G["items"]:
            it.kh_L0 = it.kh_L0_shared if name.endswith("shared") else it.kh_L0_own
        return kh.KHSpeaker(lex), ["alpha", "w", "budget"]
    m, free = em.make_rich(name[5:], lex) if name.startswith("rich:") else make(name, lex)
    if G["data"] == "connector":                     # no assassin: kappa fixed at 0, not fitted
        m.p["kappa"] = 0.0
        free = [k for k in free if k != "kappa"]
    return m, free


def scores(lp, it):
    """Per human clue: log-probability and rank (1 + number of clues with strictly higher probability)."""
    cp = it.clue_pos
    return lp[cp].astype(np.float64), np.array([int((lp > lp[p]).sum()) + 1 for p in cp])


def uniform_scores(it):
    c = len(it.cand)
    return np.full(len(it.clue_pos), -np.log(c)), np.full(len(it.clue_pos), (c + 1) / 2.0)


def cached(path, fn, arg):
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    res = fn(arg)
    pickle.dump(res, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
    return res


def jpath(kind, name):
    return os.path.join(G["out"], "jobs", f"{kind}_{name.replace('&', 'and').replace(':', '_')}.pkl")


# ------------------------------------------------------------------ in-sample fits on all data
def fit_all(name):
    return cached(jpath("fit", name), _fit_all, name)


def _fit_all(name):
    items = G["items"]; sc = [it for it in items if len(it.clue_pos)]
    t0 = time.time(); trace = []
    if name == "uniform":
        res = [uniform_scores(it) for it in sc]
        return dict(name=name, free=[], p={}, trace=[], scores=res, secs=0.0)
    m, free = build(name)
    if name.startswith("K&H"):
        trace.append(kh.fit_grid(m, items))
    elif name.startswith("rich:") and G["data"] == "cc":
        tr = em.pack(items)
        for mi in (250, 100, 100, 100, 100, 100):
            nll, _ = em.fit_fast(m.p, free, tr, m.umode, mi); trace.append(nll)
            if len(trace) > 2 and trace[-2] - trace[-1] < 0.01:
                break
    else:
        rich = name.startswith("rich:")
        for mi in ((250, 100, 100, 100, 100) if rich else (150, 150, 150, 150, 150)):
            trace.append(fit(m, items, free, maxiter=mi))
            if len(trace) > 2 and trace[-2] - trace[-1] < 0.01:
                break
    res = [scores(m.logp(it), it) for it in sc]
    return dict(name=name, free=free, p={k: (float(v) if np.isscalar(v) else v) for k, v in m.p.items()},
                trace=[float(x) for x in trace], scores=res, secs=time.time() - t0)


# ------------------------------------------------------------------ held-out predictions rebuilt from the final run's cache
def held_job(arg):
    name, f = arg
    return cached(jpath("held", f"{name}_{f}"), _held_job, arg)


def _held_job(arg):
    name, f = arg
    items, te = G["items"], G["tests"][f]
    train = [it for it, t in zip(items, te) if not t]
    test = [it for it, t in zip(items, te) if t]
    fn = name.replace("&", "and") if G["data"] == "cc" else name.replace("&", "and").replace(":", "_")
    old = pickle.load(open(os.path.join(G["final"], "jobs", f"{fn}_{f}.pkl"), "rb"))
    p_old, res_old = old[2], old[4]
    if name == "uniform":
        new = [uniform_scores(it) for it in test]
    else:
        m, free = build(name)
        m.p.update({k: p_old[k] for k in (["alpha", "w", "budget", "lapse"] if name.startswith("K&H") else free)})
        if name == "B-16":                      # same common random numbers as in the final run
            neg_loglik(m, train)
        new = [scores(m.logp(it), it) for it in test]
    # check against what the final run saved
    err = 0.0
    for (ll, rk), it, o in zip(new, test, res_old):
        if len(it.clue_pos):
            err = max(err, abs(float(it.clue_w @ ll) - o[0]))
    idx = np.where(te)[0]
    return dict(name=name, fold=f, idx=idx, scores=new, max_abs_diff_vs_final=err,
                full={k: float(v) for k, v in m.p.items() if k in ("lam", "beta", "alpha", "omega", "kappa", "eps", "gb", "g2", "lr")}
                if name in ("B-inf", BPLUS) else None)


# ------------------------------------------------------------------ MCMC (exact forward recursion, deterministic)
def mc_job(arg):
    i, key, base = arg                      # key: "all" or fold number
    it, p = G["items"][i], G["mc_p"][(base, key)]
    rs.G["mc_base_name"] = base
    out = {}
    for bi, bf in enumerate(MC_BF):
        res = MCMCSpeaker(G["lex"], G["g"], base=rs.mc_base(dict(p), bf)).forward_multi(it, MC_KS, MC_RHO)
        for ri, rho in enumerate(MC_RHO):
            for ki, K in enumerate(MC_KS):
                pk = np.clip(res[rho][K], 1e-300, None); pk = pk / pk.sum()
                out[(bi, ri, ki)] = scores(np.log(pk), it)
    return i, key, base, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cc", choices=["cc", "connector"])
    ap.add_argument("--no_mcmc", action="store_true")
    a = ap.parse_args()
    out = G["out"] = os.path.join(HERE, f"results_{a.data}")
    os.makedirs(os.path.join(out, "jobs"), exist_ok=True)
    items, tests = setup(a.data)
    sc = np.array([len(it.clue_pos) > 0 for it in items])
    sci = np.where(sc)[0]
    w = [it.clue_w for it in items]
    n = float(sum(x.sum() for x in w))
    print("[data]", G["log"], "n clues", n, flush=True)
    bases = ["B-inf"] if a.data == "cc" else ["B-inf", BPLUS]
    tag = {"B-inf": "", BPLUS: "+"}

    INS, HELD = {}, {}                      # model -> {item index: (ll per clue, rank per clue)}
    fits = {}
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        hjobs = [(m, f) for m in FIT_MODELS for f in range(len(tests))]
        for r in pool.imap_unordered(held_job, hjobs):
            HELD.setdefault(r["name"], {}).update({int(i): s for i, s in zip(r["idx"], r["scores"]) if sc[i]})
            if r["full"] is not None:
                G.setdefault("mc_p", {})[(r["name"], r["fold"])] = r["full"]
            if r["max_abs_diff_vs_final"] > 1e-6:
                print(f"  WARNING held-out rebuild of {r['name']} fold {r['fold']} differs from final by {r['max_abs_diff_vs_final']:.2e}", flush=True)
        print("[held-out] rebuilt", flush=True)
        for r in pool.imap_unordered(fit_all, FIT_MODELS):
            fits[r["name"]] = r
            INS[r["name"]] = dict(zip(sci.tolist(), r["scores"]))
            nll = -sum(float(w[i] @ s[0]) for i, s in INS[r["name"]].items())
            print(f"  fit {r['name']:18s} NLL {nll:10.3f}  trace {np.round(r['trace'], 3).tolist()} ({r['secs']:.0f}s)", flush=True)
    for b in bases:
        G["mc_p"][(b, "all")] = {k: v for k, v in fits[b]["p"].items()}

    mc_rows = []
    if not a.no_mcmc:
        G["g"] = AssocGraph(G["lex"])
        mcf = os.path.join(out, "jobs", "mcmc.pkl")
        R = pickle.load(open(mcf, "rb")) if os.path.exists(mcf) else {}
        mj = [(int(i), "all", b) for b in bases for i in sci]
        mj += [(int(i), f, b) for b in bases for f, te in enumerate(tests) for i in np.where(te & sc)[0]]
        mj = [j for j in mj if j not in R]
        print(f"[mcmc] {len(mj)} item evaluations", flush=True)
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            for k, (i, key, b, o) in enumerate(pool.imap_unordered(mc_job, mj, chunksize=2)):
                R[(i, key, b)] = o
                if k % 200 == 0:
                    print("  mcmc", k, flush=True); pickle.dump(R, open(mcf, "wb"))
        pickle.dump(R, open(mcf, "wb"))
        ch = pd.read_csv(os.path.join(G["final"], "mcmc_choices.csv"))
        if "base" not in ch:
            ch["base"] = "B-inf"
        for b in bases:
            # in-sample: beta factor and rho maximising the likelihood of ALL clues, given the base's all-data fit
            tot = np.zeros((len(MC_BF), len(MC_RHO), len(MC_KS)))
            for i in sci:
                for c, s in R[(int(i), "all", b)].items():
                    tot[c] += float(w[i] @ s[0])
            for ki, K in enumerate(MC_KS):
                bi, ri = np.unravel_index(np.argmax(tot[:, :, ki]), tot[:, :, ki].shape)
                bw = int(np.argmax(tot[:, -1, ki]))
                for nm, x, y in ((f"C{tag[b]}-{K}", bi, ri), (f"walk{tag[b]}-{K}", bw, len(MC_RHO) - 1)):
                    INS[nm] = {int(i): R[(int(i), "all", b)][(x, y, ki)] for i in sci}
                    mc_rows.append(dict(model=nm, base=b, K=K, beta_factor=MC_BF[x], rho=MC_RHO[y]))
                    HELD[nm] = {}
                for f, te in enumerate(tests):       # held-out: the settings the final run picked on training turns
                    c = ch[(ch.base == b) & (ch.fold == f) & (ch.K == K)].iloc[0]
                    hb, hr, hw = MC_BF.index(c.beta_factor), MC_RHO.index(c.rho), MC_BF.index(c.walk_beta_factor)
                    for i in np.where(te & sc)[0]:
                        HELD[f"C{tag[b]}-{K}"][int(i)] = R[(int(i), f, b)][(hb, hr, ki)]
                        HELD[f"walk{tag[b]}-{K}"][int(i)] = R[(int(i), f, b)][(hw, len(MC_RHO) - 1, ki)]

    # ---------------------------------------------------------------- tables
    def kfree(nm):
        if nm in fits:
            return len(fits[nm]["free"])
        base = BPLUS if "+" in nm.split("-")[0] else "B-inf"
        return len(fits[base]["free"]) + (2 if nm.startswith("C") else 1)

    final_il = pd.read_csv(os.path.join(G["final"], "item_ll.csv"))
    names = list(INS)
    wv = np.concatenate([w[i] for i in sci])
    cat = lambda D, j: np.concatenate([np.atleast_1d(D[int(i)][j]) for i in sci])
    grp_c = np.concatenate([[G["group"][i]] * len(w[i]) for i in sci])
    ug = np.unique(grp_c); gi = [np.where(grp_c == u)[0] for u in ug]
    rng = np.random.default_rng(0)
    picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(5000)]

    def wmedian(x):
        o = np.argsort(x); cw = np.cumsum(wv[o])
        return float(x[o][np.searchsorted(cw, cw[-1] / 2.0)])

    ll_in = {m: cat(INS[m], 0) for m in names}; ll_out = {m: cat(HELD[m], 0) for m in names}
    rk_out = {m: cat(HELD[m], 1) for m in names}
    uni_out = float(wv @ ll_out["uniform"])
    rowsT = []
    for m in names:
        k = kfree(m); nll = -float(wv @ ll_in[m]); ho = float(wv @ ll_out[m])
        col = m if m in final_il.columns else None
        chk = abs(final_il[col].sum() - ho) if col else np.nan
        r = rk_out[m]
        rowsT.append(dict(model=LABEL.get(m, m), code_name=m, k=k, n=n, nll=nll, ll_per_clue_insample=-nll / n,
                          AIC=2 * nll + 2 * k, BIC=2 * nll + k * np.log(n),
                          heldout_ll_per_clue=ho / n, heldout_check_vs_final=chk,
                          perplexity=float(np.exp(-ho / n)), pseudo_R2=1 - ho / uni_out,
                          top1=float(wv @ (r <= 1)) / n, top5=float(wv @ (r <= 5)) / n, top10=float(wv @ (r <= 10)) / n,
                          median_rank=wmedian(r), free_parameters=K_NOTE.get(m, "base fit (two-stage) + beta factor" + (", rho" if m.startswith("C") else ""))))
    T = pd.DataFrame(rowsT)
    if a.data == "connector":               # crowd ceiling from the final run (not a search model; no AIC)
        crowd = final_il["crowd"].sum() / n
        T["gap_to_crowd"] = T.heldout_ll_per_clue - crowd
    for c in ("AIC", "BIC"):
        d = T[c] - T[c].min(); T["d" + c] = d
        wgt = np.exp(-0.5 * d); T[c + "_weight"] = wgt / wgt.sum()
    for c, asc in (("AIC", True), ("BIC", True), ("heldout_ll_per_clue", False)):
        T["rank_" + c.replace("heldout_ll_per_clue", "heldout")] = T[c].rank(ascending=asc, method="min").astype(int)
    T = T.sort_values("AIC")
    T.to_csv(os.path.join(out, "table.csv"), index=False)

    # key contrasts: in-sample difference in AIC with a bootstrap over boards (refit not repeated)
    con = []
    idx = dict(zip(T.code_name, T.k))
    for x, y in ((BPLUS, BPLUS_NB), (BPLUS, "B-inf"), (BPLUS, BPM), ("B-inf", "no-board"), ("B-inf", "B-16"), (BPLUS, "A"), (BPLUS, "K&H-shared"), (BPLUS, "K&H")):
        d = ll_in[x] - ll_in[y]; dk = idx[x] - idx[y]
        bs = np.array([2 * float(wv[ix] @ d[ix]) for ix in picks])
        con.append(dict(a=LABEL.get(x, x), b=LABEL.get(y, y), dk=dk, two_dLL=2 * float(wv @ d), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                        dAIC_b_minus_a=2 * float(wv @ d) - 2 * dk, dBIC_b_minus_a=2 * float(wv @ d) - dk * np.log(n),
                        heldout_dLL_per_clue=float(wv @ (ll_out[x] - ll_out[y])) / n))
    pd.DataFrame(con).to_csv(os.path.join(out, "contrasts.csv"), index=False)

    prm = [dict(model=LABEL.get(m, m), k=len(r["free"]), free=" ".join(r["free"]), secs=r["secs"],
                nll_trace=" > ".join(f"{x:.3f}" for x in r["trace"]), **{k: v for k, v in r["p"].items()}) for m, r in fits.items()]
    pd.DataFrame(prm).to_csv(os.path.join(out, "params.csv"), index=False)
    pd.DataFrame(mc_rows).to_csv(os.path.join(out, "mcmc_insample_choices.csv"), index=False)
    ids = np.concatenate([[G["ids"][i]] * len(w[i]) for i in sci])
    for nm, D in (("insample_items.csv", ll_in), ("heldout_items.csv", ll_out), ("heldout_ranks.csv", rk_out)):
        pd.DataFrame({"item": ids, "weight": wv, **{LABEL.get(m, m): D[m] for m in names}}).to_csv(os.path.join(out, nm), index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(T.drop(columns=["free_parameters", "code_name"]).round(3).to_string(index=False))
    print(pd.DataFrame(con).round(3).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
