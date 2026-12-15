"""The FINAL model set (run_spec.py --final) on the Connector data (Kumar & Hawkins's own dataset).

Same model code, same fixed settings and the same evaluation as the final Cultural Codes run:
case-folded SWOW lexicon, all-SWOW memory, lambda fixed at 5.6, every fit restarted once,
held-out log-likelihood per human clue over the legal vocabulary V(board), 5 folds grouped by
board (no board in both train and test), 95% CIs from a bootstrap over boards.

What Connector forces us to change (nothing else differs):
  1. Items. One item = one word pair on its 20-word board (2 targets, 18 other words) with ALL
     the clues people gave for it (about 37 per pair), so every likelihood is weighted by clue
     counts. Cultural Codes has one clue per turn.
  2. No assassin, so kappa has nothing to act on: it is fixed at 0 and not fitted.
  3. Folds and bootstrap groups are the 20 boards (3 pairs each). Cultural Codes used the
     team's leakage groups.
  4. B+ is fitted with models.fit on RichSpeaker.logp (count-weighted); the Cultural Codes run
     used the batched explore_memory.fit_fast, which is the same maths for one clue per item.
  5. Three board words are not SWOW cues (Baptist, bandanna, bluejay; never targets).
     --rule strict  drops their 3 boards, as the Cultural Codes rule does (51 pairs)
     --rule all     keeps all 60 pairs and deletes those words from the modelled board
  6. MCMC: beta factor and rho are picked on all training pairs of the fold (48 or fewer;
     Cultural Codes used 150 training turns). Run on both bases: B-inf (as in the final
     table) and B+.
Extra rows, not in the Cultural Codes table:
  "(CC params)"  the model with the parameters fitted on Cultural Codes (official split fit),
                 applied to Connector with no refitting at all
  crowd          leave-one-out share of the other givers of the same pair, mixed with a uniform
                 floor (floor weight picked on the training folds). Not a model of search.
Column ll_clueset: the same predictions renormalised over only the clues people gave for that
pair (Kumar & Hawkins's response space).

    python connector_final/run_connector_final.py --rule strict
    python connector_final/run_connector_final.py --rule all
Writes results/connector_final_<rule>/{summary.csv, contrasts.csv, by_level.csv, item_ll.csv,
params.csv, mcmc_choices.csv, data_log.csv}. Jobs are cached in <out>/jobs.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import baselines_kh as kh                                   # noqa: E402
import explore_memory as em                                 # noqa: E402
import run_spec as rs                                       # noqa: E402
from mcmc_speaker import AssocGraph, MCMCSpeaker            # noqa: E402
from models import Item, SamplingSpeaker, fit, logsumexp    # noqa: E402
from run_team_split import make                             # noqa: E402
from semantics import DATA, Lexicon                         # noqa: E402

G = {}
BPLUS, BPLUS_NB = "rich:back+two", "rich:nb-back+two"
FIT_MODELS = [BPLUS, "rich:back+two+pm", BPLUS_NB, "B-16", "B-inf", "A", "no-board", "B-1",
              "K&H", "K&H-shared", "uniform", "crowd"]
TRANSFER = [BPLUS, BPLUS_NB, "B-inf", "no-board", "B-1", "A", "K&H", "K&H-shared"]
MC_KS, MC_BF, MC_RHO = rs.MC_KS, rs.MC_BF, rs.MC_RHO
MC_BASES = {"B-inf": "", BPLUS: "+"}                       # C-16 = on B-inf; C+-16 = on B+
DELTAS = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def build_items(lex, rule):
    has_row = np.asarray(lex.W.sum(1)).ravel() > 0
    swow = lambda w: w in lex.idx and has_row[lex.idx[w]]
    trials = pd.read_csv(os.path.join(DATA, "connector_trials.csv"))
    pairs = pd.read_csv(os.path.join(DATA, "connector_pairs.csv"))
    boards = json.load(open(os.path.join(DATA, "connector_boards.json")))
    trials = trials.assign(clue=trials.Clue1.astype(str).str.lower().str.strip())
    board_of = {(r.Experiment, r.Word1, r.Word2): r.boardnames for r in pairs.itertuples()}
    items, cache = [], {}
    log = dict(pairs=0, trials=len(trials), drop_board_not_swow=0, board_words_removed=0)
    for (exp, w1, w2), g in trials.groupby(["Experiment", "Word1", "Word2"]):
        log["pairs"] += 1
        bname = board_of[(exp, w1, w2)]
        others = [w for w in boards[bname] if w not in (w1, w2)]
        assert swow(w1) and swow(w2)
        bad = [w for w in others if not swow(w)]
        if bad and rule == "strict":
            log["drop_board_not_swow"] += 1; continue
        log["board_words_removed"] += len(bad)
        it = Item(targets=[w1, w2], bystanders=[w for w in others if swow(w)], clues=dict(Counter(g.clue)),
                  meta=dict(experiment=exp, level=g.Level.iloc[0], board=bname, pair=f"{exp}:{w1}-{w2}", n_trials=len(g)))
        items.append(it.prepare(lex, cache))
    log.update(kept_pairs=len(items), kept_trials=int(sum(it.meta["n_trials"] for it in items)),
               scorable_clues=int(sum(it.clue_w.sum() for it in items)),
               unscorable_clues=int(sum(it.n_oov for it in items)), boards=len(set(it.meta["board"] for it in items)))
    return items, log


def splits(items, k=5):
    """Same rule as run_spec.splits: groups shuffled with seed 42, each put in the smallest fold."""
    grp = np.array([it.meta["board"] for it in items])
    ug, size = np.unique(grp, return_counts=True)
    order = np.random.default_rng(42).permutation(len(ug))
    load, fold_g = np.zeros(k), {}
    for j in order:
        f = int(np.argmin(load)); fold_g[ug[j]] = f; load[f] += size[j]
    fold_of = np.array([fold_g[g] for g in grp])
    return [fold_of == f for f in range(k)]


def score(lp, it):
    """Count-weighted: summed LL of the human clues, number of them in the model's top 5,
    and summed LL after renormalising over the clues people gave for this pair."""
    cp, cw = it.clue_pos, it.clue_w
    top5 = sum(w for p, w in zip(cp, cw) if (lp > lp[p]).sum() < 5)
    return float(cw @ lp[cp]), float(top5), float(cw @ (lp[cp] - logsumexp(lp[cp])))


def crowd_lp(it, delta):
    """Leave-one-out: probability of a clue = share of the OTHER scorable clues of the pair."""
    n = it.clue_w.sum()
    p = (1 - delta) * (it.clue_w - 1) / (n - 1) + delta / len(it.cand)
    return float(it.clue_w @ np.log(p))


def build_model(name):
    lex = G["lex"]
    if name.startswith("K&H"):
        return kh.KHSpeaker(lex), None
    if name.startswith("rich:"):
        m, free = em.make_rich(name[5:], lex)
    else:
        m, free = make(name, lex)
    m.p["kappa"] = 0.0                                   # no assassin on Connector
    return m, [k for k in free if k != "kappa"]


def set_kh(items, name):
    src = "kh_L0_shared" if name.endswith("shared") else "kh_L0_own"
    for it in items:
        it.kh_L0 = getattr(it, src)


def fit_job(arg):
    name, f = arg
    path = os.path.join(G["out"], "jobs", f"{name.replace('&', 'and').replace(':', '_')}_{f}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    res = _fit_job(arg)
    pickle.dump(res, open(path, "wb"))
    return res


def _fit_job(arg):
    name, f = arg
    items, te = G["items"], G["tests"][f]
    train = [it for it, t in zip(items, te) if not t]
    test = [it for it, t in zip(items, te) if t]
    t0, full = time.time(), None
    if name == "uniform":
        p, nll = {}, np.nan
        res = [(-it.clue_w.sum() * np.log(len(it.cand)), 5.0 * it.clue_w.sum() / len(it.cand), np.nan) for it in test]
    elif name == "crowd":
        tr = [sum(crowd_lp(it, d) for it in train) for d in DELTAS]
        d = DELTAS[int(np.argmax(tr))]; p, nll = dict(delta=d), -max(tr)
        res = [(crowd_lp(it, d), np.nan, np.nan) for it in test]
    elif name.startswith("K&H"):
        set_kh(items, name)
        m, _ = build_model(name); nll = kh.fit_grid(m, train); p = dict(m.p)
        res = [score(m.logp(it), it) for it in test]
    else:
        m, free = build_model(name)
        rich = name.startswith("rich:")
        nll1 = fit(m, train, free, maxiter=250 if rich else 150)
        nll = fit(m, train, free, maxiter=100 if rich else 150)          # restart from the optimum
        p = {k: m.p[k] for k in free}
        if name in rs.USES_LAM or rich:
            p["lam"] = m.p["lam"]
        if rich:
            z = np.array([0.0, m.p["gb"], m.p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
            p.update(w_fwd=w[0], w_back=w[1], w_two=w[2], r=float(np.exp(m.p["lr"])))
        p.update(nll_first=nll1, **m.fit_info)
        res = [score(m.logp(it), it) for it in test]
        full = dict(m.p)
    return name, f, p, nll, res, time.time() - t0, full


def transfer_job(name):
    """Cultural Codes parameters (official-split fit), no refitting on Connector."""
    items = G["items"]
    cc = G["cc_params"]; row = cc[cc.model == name].iloc[0].dropna()
    m, free = build_model(name)
    if name.startswith("K&H"):
        set_kh(items, name)
        m.p.update(alpha=float(row["alpha"]), w=float(row["w"]), budget=int(row["budget"]), lapse=float(row.get("lapse", 0.0)))
        used = dict(m.p)
    else:
        used = {k: float(row[k]) for k in free}
        m.p.update(used)
    return name, used, [score(m.logp(it), it) for it in items]


def mc_job(arg):
    i, f, base = arg
    it, p = G["items"][i], G["full_p"][(base, f)]
    rs.G["mc_base_name"] = base
    L = np.zeros((len(MC_BF), len(MC_RHO), len(MC_KS))); T = np.zeros_like(L); R = np.zeros_like(L)
    for bi, bf in enumerate(MC_BF):
        res = MCMCSpeaker(G["lex"], G["g"], base=rs.mc_base(p, bf)).forward_multi(it, MC_KS, MC_RHO)
        for ri, rho in enumerate(MC_RHO):
            for ki, K in enumerate(MC_KS):
                pk = np.clip(res[rho][K], 1e-300, None); pk = pk / pk.sum()
                L[bi, ri, ki], T[bi, ri, ki], R[bi, ri, ki] = score(np.log(pk), it)
    return i, f, base, L, T, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="strict", choices=["strict", "all"])
    ap.add_argument("--no_mcmc", action="store_true")
    a = ap.parse_args()
    out = G["out"] = os.path.join(ROOT, "results", f"connector_final_{a.rule}")
    os.makedirs(os.path.join(out, "jobs"), exist_ok=True)
    SamplingSpeaker.fallback = "swow"                                    # all-SWOW memory, as --final
    kh.CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kh_cache")
    lex = G["lex"] = rs.G["lex"] = em.G["lex"] = Lexicon.load(space="swow", casefold=True)
    items, log = build_items(lex, a.rule)
    G["items"] = items
    targets = sorted(set(w for it in items for w in it.targets))
    counts, wv = kh.walk_counts(targets), kh.walk_vocab()
    assert all(t in counts for t in targets)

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
    G["tests"] = tests = splits(items)
    G["cc_params"] = pd.read_csv(os.path.join(ROOT, "results", "spec_team_final", "params.csv"))
    n = np.array([it.clue_w.sum() for it in items])
    log.update(n_splits=len(tests), test_pairs_per_fold=str([int(t.sum()) for t in tests]))
    print("[data]", log, flush=True)
    pd.Series(log).to_csv(os.path.join(out, "data_log.csv"))

    LL, T5, RS, prm = {}, {}, {}, []
    G["full_p"] = {}
    jobs = [(m, f) for m in FIT_MODELS for f in range(len(tests))]
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for name, f, p, nll, res, secs, full in pool.imap_unordered(fit_job, jobs):
            idx = np.where(tests[f])[0]
            for i, (ll, t5, r) in zip(idx, res):
                LL[(name, i)], T5[(name, i)], RS[(name, i)] = ll, t5, r
            if full is not None:
                G["full_p"][(name, f)] = full
            prm.append(dict(model=name, fold=f, train_nll=nll, **p))
            print(f"  {name:18s} fold {f}: test LL/clue {sum(r[0] for r in res) / n[idx].sum():.3f} ({secs:.0f}s)", flush=True)
        for name, used, res in pool.imap_unordered(transfer_job, TRANSFER):
            nm = name + " (CC params)"
            for i, (ll, t5, r) in enumerate(res):
                LL[(nm, i)], T5[(nm, i)], RS[(nm, i)] = ll, t5, r
            prm.append(dict(model=nm, fold=-1, **used))
    pd.DataFrame(prm).sort_values(["model", "fold"]).to_csv(os.path.join(out, "params.csv"), index=False)

    if not a.no_mcmc:
        G["g"] = AssocGraph(lex)
        mcf = os.path.join(out, "jobs", "mcmc.pkl")
        R = pickle.load(open(mcf, "rb")) if os.path.exists(mcf) else {}
        mj = [(i, f, b) for b in MC_BASES for f in range(len(tests)) for i in range(len(items)) if (i, f, b) not in R]
        print(f"[mcmc] {len(mj)} item evaluations", flush=True)
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            for k, (i, f, b, L, T, S) in enumerate(pool.imap_unordered(mc_job, mj, chunksize=2)):
                R[(i, f, b)] = (L, T, S)
                if k % 100 == 0:
                    print("  mcmc", k, flush=True); pickle.dump(R, open(mcf, "wb"))
        pickle.dump(R, open(mcf, "wb"))
        ch = []
        for b, tag in MC_BASES.items():
            for f, te in enumerate(tests):
                Ltr = np.sum([R[(i, f, b)][0] for i in np.where(~te)[0]], axis=0)
                for ki, K in enumerate(MC_KS):
                    bi, ri = np.unravel_index(np.argmax(Ltr[:, :, ki]), Ltr[:, :, ki].shape)
                    bw = int(np.argmax(Ltr[:, -1, ki]))
                    ch.append(dict(base=b, fold=f, K=K, beta_factor=MC_BF[bi], rho=MC_RHO[ri], walk_beta_factor=MC_BF[bw]))
                    for i in np.where(te)[0]:
                        L, T, S = R[(int(i), f, b)]
                        for nm, x, y in ((f"C{tag}-{K}", bi, ri), (f"walk{tag}-{K}", bw, len(MC_RHO) - 1)):
                            LL[(nm, i)], T5[(nm, i)], RS[(nm, i)] = L[x, y, ki], T[x, y, ki], S[x, y, ki]
        pd.DataFrame(ch).to_csv(os.path.join(out, "mcmc_choices.csv"), index=False)

    names = sorted(set(m for m, _ in LL))
    col = lambda D: pd.DataFrame({m: [D[(m, i)] for i in range(len(items))] for m in names},
                                 index=[it.meta["pair"] for it in items])
    il, t5, rsd = col(LL), col(T5), col(RS)
    meta = pd.DataFrame(dict(board=[it.meta["board"] for it in items], level=[it.meta["level"] for it in items],
                             experiment=[it.meta["experiment"] for it in items], n_clues=n), index=il.index)
    pd.concat([meta, il], axis=1).to_csv(os.path.join(out, "item_ll.csv"), index_label="pair")
    # 95% CI: bootstrap over boards
    grp = meta.board.to_numpy(); ug = np.unique(grp); gi = [np.where(grp == u)[0] for u in ug]
    rng = np.random.default_rng(0)
    picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(5000)]

    def contrast(x, y):
        d = (il[x] - il[y]).to_numpy(); bs = np.array([d[ix].sum() / n[ix].sum() for ix in picks])
        return d.sum() / n.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    summ = []
    for m in names:
        a1, a2 = contrast(m, "B-inf"), contrast(m, BPLUS)
        bs = np.array([il[m].to_numpy()[ix].sum() / n[ix].sum() for ix in picks])
        summ.append(dict(model=m, ll_per_clue=il[m].sum() / n.sum(), ll_lo=np.percentile(bs, 2.5), ll_hi=np.percentile(bs, 97.5),
                         top5=t5[m].sum(min_count=1) / n.sum(), ll_clueset=rsd[m].sum(min_count=1) / n.sum(),
                         diff_vs_Binf=a1[0], vs_Binf_lo=a1[1], vs_Binf_hi=a1[2],
                         diff_vs_Bplus=a2[0], vs_Bplus_lo=a2[1], vs_Bplus_hi=a2[2], n_clues=int(n.sum()), n_pairs=len(items)))
    summ = pd.DataFrame(summ).sort_values("ll_per_clue", ascending=False)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    lv = []
    for key in ("level", "experiment"):
        for v, ix in meta.groupby(key).indices.items():
            lv.append(dict(split=key, value=v, n_clues=int(n[ix].sum()), **{m: il[m].to_numpy()[ix].sum() / n[ix].sum() for m in names}))
    pd.DataFrame(lv).to_csv(os.path.join(out, "by_level.csv"), index=False)
    pairs = [(BPLUS, BPLUS_NB), (BPLUS, "B-inf"), (BPLUS, "A"), (BPLUS, "K&H"), (BPLUS, "K&H-shared"), (BPLUS, "crowd"),
             ("B-inf", "no-board"), ("B-inf", "B-16"), ("B-1", "K&H-shared"), (BPLUS, BPLUS + " (CC params)")]
    if not a.no_mcmc:
        pairs += [("C+-16", BPLUS), ("C+-64", BPLUS), ("C-16", "B-inf"), ("C-64", "B-inf"), ("walk+-64", BPLUS)]
    ct = pd.DataFrame([dict(a=x, b=y, **dict(zip(("diff", "ci_lo", "ci_hi"), contrast(x, y)))) for x, y in pairs])
    ct.to_csv(os.path.join(out, "contrasts.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False)); print(ct.round(3).to_string(index=False)); print("wrote", out)


if __name__ == "__main__":
    main()
