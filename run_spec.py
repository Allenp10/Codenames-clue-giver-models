"""Every model on the SAME rows, following the team spec (14 Dec).

Data spec
  * Cultural Codes, turns with 2 or 3 targets only.
  * Words with no SWOW-EN18 cue row (march, roulette, centaur, undertaker):
    default: drop every turn that has one ANYWHERE on the board (775 of 1,441
    turns go without --casefold; with --casefold 'march' is found as the SWOW cue 'March', see the
    FINAL configuration below). --board_rule remove instead drops
    turns with such a TARGET (125) and deletes the word from the board when it
    is an assassin or bystander (sensitivity check, keeps 1,316 turns).
    Either way every board word left is a SWOW cue.
  * A clue is scored only if it is in the shared lexicon (11.5k words) and is a
    legal clue for that board; other turns stay in the fits as unscored.
Splits
  --split team   the team's official grouped 80/20 split (data/team_split/rows.csv,
                 from the team's split_manifest.json, seed 42); 2-3 target rows of it
  --split cv5    5-fold CV over the same leakage groups (no board shared across folds)
Models (all fitted on train only, scored on test, LL in nats per clue over the
same legal vocabulary V(board)):
  uniform, A, B-1, B-16, B-inf, no-board         (run_team_split.py definitions)
  K&H                                             (baselines_kh.py, their grid)
  C-16, C-64, walk-16, walk-64                    (mcmc_speaker.py, Model C;
        memory, lambda, kappa from that split's B-inf fit; beta factor and rho
        picked on 150 training turns, as in archive/run_mcmc_cv5.py)

    python run_spec.py --split team      # ~35 min on 4 cores
    python run_spec.py --split cv5       # ~45 min on 4 cores
    python run_spec.py --split cv5 --memory swow   # all-SWOW memory (fallback uses SWOW-space similarity)
FINAL configuration (writes results/spec_<split>_final/):
    python run_spec.py --split cv5  --final [--rich NAME,...]
    python run_spec.py --split team --final [--rich NAME,...]
  --final = --memory swow --casefold --full_board: every model uses SWOW only (no word
  vectors); the SWOW cue 'March' is matched to the board word 'march'; and the board is
  the complete board (the giver's other green words are added as non-targets).
  K&H is fitted twice: with its published embedding ("K&H") and with the same SWOW
  embedding as the other models ("K&H-shared"). Every fit is restarted once from its
  optimum; params.csv keeps both NLLs and the optimiser's convergence flag, and only
  the parameters a model actually uses. CIs resample leakage groups (boards), not clues.
  --rich adds RichSpeaker variants from explore_memory.py (e.g. back+two+pm).
  Jobs are cached in <out>/jobs, so an interrupted run resumes.
Writes results/spec_<split>/{summary.csv, item_ll.csv, params.csv, mcmc_choices.csv, figure.png}
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time

import numpy as np
import pandas as pd

import baselines_kh as kh
from mcmc_speaker import AssocGraph, MCMCSpeaker
from models import Item, SamplingSpeaker, fit
from run_team_split import make
from semantics import DATA, HERE, Lexicon

G = {}
FIT_MODELS = ["B-16", "B-inf", "A", "no-board", "B-1", "K&H", "uniform"]
MC_KS, MC_BF, MC_RHO = [16, 64], [1.0, 1.5, 2.25], [0.0, 0.5, 0.8, 0.95, 1.0]
N_TRAIN_MC = 150


def green_lookup():
    """The clue file leaves out the giver's other (non-target) green words that are still
    on the board. They are in the target-selection file; match on (targets, assassins, bystanders).
    (Found in the 14 Dec Codenames-specific fixes analysis: fixes_2026-12-14/.)"""
    ts = pd.read_csv(os.path.join(DATA, "cultural_codes_target_selection.csv"))
    key = {}
    for r in ts.itertuples():
        key.setdefault((r.chosen, r.assassins, r.bystanders), set()).add(tuple(sorted(r.green.split("|"))))
    return key


def build_items(lex, rule="drop", full_board=False):
    """full_board=True: the modelled board is the complete board (targets, assassins,
    bystanders AND the giver's other green words, added as non-targets); the SWOW-cue
    rule then applies to those words too."""
    has_row = np.asarray(lex.W.sum(1)).ravel() > 0
    swow = lambda w: w in lex.idx and has_row[lex.idx[w]]
    greens = green_lookup() if full_board else None
    df = pd.read_csv(os.path.join(DATA, "cultural_codes_clues.csv"))
    nt = df.targets.str.count(r"\|") + 1
    df = df[(nt >= 2) & (nt <= 3)]
    items, rows, cache = [], [], {}
    log = dict(turns=len(df), drop_target_not_swow=0, drop_not_in_lexicon=0, board_words_removed=0)
    for r in df.itertuples():
        T = r.targets.split("|")
        if not all(swow(w) for w in T):
            log["drop_target_not_swow"] += 1; continue
        if rule == "drop" and not all(swow(w) for w in r.assassins.split("|") + r.bystanders.split("|")):
            log["drop_board_not_swow"] = log.get("drop_board_not_swow", 0) + 1; continue
        A = [w for w in r.assassins.split("|") if swow(w)]
        D = [w for w in r.bystanders.split("|") if swow(w)]
        log["board_words_removed"] += len(r.assassins.split("|")) + len(r.bystanders.split("|")) - len(A) - len(D)
        if full_board:
            g = greens.get((r.targets, r.assassins, r.bystanders), set())
            if len(g) != 1 or not set(T) <= set(next(iter(g))):
                log["drop_no_green_match"] = log.get("drop_no_green_match", 0) + 1; continue
            other = [w for w in next(iter(g)) if w not in T]
            if rule == "drop" and not all(swow(w) for w in other):
                log["drop_green_not_swow"] = log.get("drop_green_not_swow", 0) + 1; continue
            D = D + [w for w in other if swow(w)]
        it = Item(targets=T, assassins=A, bystanders=D, clues={str(r.clue): 1})
        if not (all(lex.has(w) for w in it.board) and all(lex.has_vector(w) for w in it.targets)):
            log["drop_not_in_lexicon"] += 1; continue
        items.append(it.prepare(lex, cache)); rows.append(r.Index)
    log["kept"] = len(items); log["scorable"] = int(sum(len(it.clue_pos) > 0 for it in items))
    return items, np.array(rows), log


def splits(rows, mode):
    """Team split = the team's official grouped split (data/team_split/, made on
    9 Dec: seed 42, ~20% test, no shared board / assassin set /
    profile pair across train and test). cvN = N folds over the same leakage
    groups (groups shuffled with seed 42, each put in the currently smallest fold)."""
    tab = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index")
    if mode == "team":
        return [tab.is_test.reindex(rows).to_numpy(bool)]
    k = int(mode[2:])
    grp = tab.leakage_group.reindex(rows).to_numpy()
    ug, size = np.unique(grp, return_counts=True)
    order = np.random.default_rng(42).permutation(len(ug))
    load, fold_g = np.zeros(k), {}
    for j in order:
        f = int(np.argmin(load)); fold_g[ug[j]] = f; load[f] += size[j]
    fold_of = np.array([fold_g[g] for g in grp])
    return [fold_of == f for f in range(k)]


def score(lp, it):
    pos = it.clue_pos[0]
    return float(lp[pos]), float((lp > lp[pos]).sum() < 5)


USES_LAM = {"A", "B-16", "B-inf"}


def fit_job(arg):
    name, f = arg
    path = os.path.join(G["out"], "jobs", f"{name.replace('&', 'and')}_{f}.pkl")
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
    t0 = time.time()
    if name == "uniform":
        p, nll = {}, np.nan
        lps = [np.full(len(it.cand), -np.log(len(it.cand))) for it in test]
        res = [(lp[0], 5.0 / len(lp)) if len(it.clue_pos) else (np.nan, np.nan) for lp, it in zip(lps, test)]
        return name, f, p, nll, res, time.time() - t0
    elif name.startswith("K&H"):
        src = "kh_L0_shared" if name.endswith("shared") else "kh_L0_own"
        for it in items:                       # choose the embedding behind K&H's listener
            it.kh_L0 = getattr(it, src, it.kh_L0)
        m = kh.KHSpeaker(G["lex"]); nll = kh.fit_grid(m, train); p = dict(m.p)
        lps = [m.logp(it) for it in test]
    else:
        if name.startswith("rich:"):
            import explore_memory as em
            m, free = em.make_rich(name[5:], G["lex"])
        else:
            m, free = make(name, G["lex"])
        if name.startswith("rich:"):            # batched likelihood (identical maths, see explore_memory.py)
            em.G["lex"] = G["lex"]; tr = em.pack(train)
            nll1, _ = em.fit_fast(m.p, free, tr, m.umode, 15 if G["maxiter"] < 50 else 250)
            nll, info = em.fit_fast(m.p, free, tr, m.umode, 15 if G["maxiter"] < 50 else 100)
            m.fit_info = dict(nfev=-1, **info)
        else:
            nll1 = fit(m, train, free, maxiter=G["maxiter"])
            nll = fit(m, train, free, maxiter=G["maxiter"]) if G["restart"] else nll1     # restart from the optimum
        p = {k: m.p[k] for k in free}                                                # only parameters the model uses
        if name in USES_LAM or name.startswith("rich:"):
            p["lam"] = m.p["lam"]
        if name.startswith("rich:"):
            z = np.array([0.0, m.p["gb"], m.p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
            p.update(w_fwd=w[0], w_back=w[1], w_two=w[2], r=float(np.exp(m.p["lr"])))
            G["rich_p"][(name, f)] = dict(m.p)
        p.update(nll_first=nll1, **m.fit_info)
        lps = [m.logp(it) for it in test]
        if name == "B-inf" or name == G.get("mc_base_name"):
            p["_full"] = dict(m.p)
    res = [score(lp, it) if len(it.clue_pos) else (np.nan, np.nan) for lp, it in zip(lps, test)]
    return name, f, p, nll, res, time.time() - t0


def mc_base(p, bf):
    if G.get("mc_base_name", "B-inf").startswith("rich:"):
        import explore_memory as em
        b, _ = em.make_rich(G["mc_base_name"][5:], G["lex"])
        b.p.update(p)
    else:
        b = SamplingSpeaker(G["lex"], K=np.inf, seed_mode="both", retrieval="swow", listener="L0")
        b.p.update({k: p[k] for k in ("lam", "alpha", "omega", "kappa", "eps")})
    b.p["beta"] = p["beta"] * bf
    return b


def mc_job(arg):
    i, f = arg
    it, p = G["items"][i], G["binf"][f]
    L = np.zeros((len(MC_BF), len(MC_RHO), len(MC_KS))); T = np.zeros_like(L)
    for bi, bf in enumerate(MC_BF):
        res = MCMCSpeaker(G["lex"], G["g"], base=mc_base(p, bf)).forward_multi(it, MC_KS, MC_RHO)
        for ri, rho in enumerate(MC_RHO):
            for ki, K in enumerate(MC_KS):
                pk = np.clip(res[rho][K], 1e-300, None); pk = pk / pk.sum()
                L[bi, ri, ki], T[bi, ri, ki] = score(np.log(pk), it)
    return i, f, L, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="team", help="team | cv5 | cvN")
    ap.add_argument("--quick", action="store_true", help="smoke test: 120 turns, few optimiser steps")
    ap.add_argument("--no_mcmc", action="store_true")
    ap.add_argument("--board_rule", default="drop", choices=["drop", "remove"])
    ap.add_argument("--memory", default="vec", choices=["vec", "swow"],
                    help="fallback similarity inside memory q: word vectors (default) or SWOW-space similarity (all-SWOW memory)")
    ap.add_argument("--full_board", action="store_true", help="add the giver's other green words to the board (complete board)")
    ap.add_argument("--casefold", action="store_true", help="match SWOW 'March' to the board word 'march' (787 turns)")
    ap.add_argument("--final", action="store_true", help="= --memory swow --casefold --full_board, restarts, K&H with both embeddings; writes spec_<split>_final")
    ap.add_argument("--rich", default="", help="comma list of explore_memory.py variants to add (e.g. back+two+pm)")
    ap.add_argument("--mc_base", default="B-inf", help="model whose fit supplies the MCMC target (B-inf or rich:NAME)")
    a = ap.parse_args()
    if a.final:
        a.memory, a.casefold, a.full_board = "swow", True, True
    G["maxiter"] = 15 if a.quick else 150
    G["restart"] = a.final and not a.quick
    G["mc_base_name"] = a.mc_base
    G["rich_p"] = {}
    if a.memory == "swow":
        SamplingSpeaker.fallback = "swow"       # eps fallback of memory in the listener's SWOW space
    tag = "_final" if a.final else ("_swowmem" if a.memory == "swow" else "") + ("_casefold" if a.casefold else "")
    out = G["out"] = os.path.join(HERE, "results", f"spec_{a.split}" + tag + ("_remove" if a.board_rule == "remove" else "") + ("_quick" if a.quick else ""))
    os.makedirs(os.path.join(out, "jobs"), exist_ok=True)
    lex = G["lex"] = Lexicon.load(space="swow", casefold=a.casefold)
    items, rows, log = build_items(lex, a.board_rule, a.full_board)
    if a.quick:
        items, rows = items[:120], rows[:120]
    G["items"] = items
    targets = sorted(set(w for it in items for w in it.targets))
    fit_models = list(FIT_MODELS)
    counts, wv = kh.walk_counts(targets), kh.walk_vocab()
    if a.final:                                 # K&H with the shared SWOW embedding as well
        class _Shared:
            def sim01(self, x, y):
                return (lex.sim(lex.ids(x), lex.ids(y)).astype(np.float64) + 1.0) / 2.0
        kh.KHSpeaker.prepare(items, lex, _Shared(), counts, wv)
        for it in items:
            it.kh_L0_shared, it.kh_L0 = it.kh_L0, None
        fit_models.insert(fit_models.index("K&H") + 1, "K&H-shared")
    kh.KHSpeaker.prepare(items, lex, kh.KHEmbeddings(), counts, wv)
    for it in items:
        it.kh_L0_own = it.kh_L0
    if a.rich:
        import explore_memory as em
        em.add_memory_rows(items, lex)
        fit_models = ["rich:" + n for n in a.rich.split(",")] + fit_models
    G["tests"] = tests = splits(rows, a.split)
    sc = np.array([len(it.clue_pos) > 0 for it in items])
    log.update(n_splits=len(tests), test_turns=int(tests[0].sum()), scorable_test_clues=int(sum((t & sc).sum() for t in tests)))
    print("[data]", log, flush=True)
    pd.Series(log).to_csv(os.path.join(out, "data_log.csv"))

    jobs = [(n, f) for n in fit_models for f in range(len(tests))]
    LL, T5, prm = {}, {}, []
    with mp.get_context("fork").Pool(min(os.cpu_count(), len(jobs))) as pool:
        for name, f, p, nll, res, secs in pool.imap_unordered(fit_job, jobs):
            idx = np.where(tests[f])[0]
            for i, (ll, t5) in zip(idx, res):
                LL[(name, i)], T5[(name, i)] = ll, t5
            full = p.pop("_full", None)
            if full is not None:
                G.setdefault("full_p", {})[(name, f)] = full
            prm.append(dict(model=name, fold=f, train_nll=nll, **p))
            print(f"  {name:9s} split {f}: test LL/clue {np.nanmean([r[0] for r in res]):.3f} ({secs:.0f}s)", flush=True)
    prm = pd.DataFrame(prm).sort_values(["model", "fold"])
    prm.to_csv(os.path.join(out, "params.csv"), index=False)

    if not a.no_mcmc:
        G["g"] = AssocGraph(lex)
        G["binf"] = {f: p for (n, f), p in G["full_p"].items() if n == a.mc_base}
        rng = np.random.default_rng(1); mj = []
        for f, te in enumerate(tests):
            tr = rng.choice(np.where(~te & sc)[0], min(N_TRAIN_MC, int((~te & sc).sum())), replace=False)
            mj += [(int(i), f) for i in np.concatenate([np.where(te & sc)[0], tr])]
        print(f"[mcmc] {len(mj)} item evaluations", flush=True)
        mcf = os.path.join(out, "jobs", "mcmc.pkl")
        R = pickle.load(open(mcf, "rb")) if os.path.exists(mcf) else {}
        mj = [j for j in mj if j not in R]
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            for k, (i, f, L, T) in enumerate(pool.imap_unordered(mc_job, mj, chunksize=4)):
                R[(i, f)] = (L, T)
                if k % 200 == 0:
                    print("  mcmc", k, flush=True); pickle.dump(R, open(mcf, "wb"))
        pickle.dump(R, open(mcf, "wb"))
        ch = []
        for f, te in enumerate(tests):
            tr = [i for (i, ff) in R if ff == f and not te[i]]
            Ltr = np.mean([R[(i, f)][0] for i in tr], axis=0)
            for ki, K in enumerate(MC_KS):
                bi, ri = np.unravel_index(np.argmax(Ltr[:, :, ki]), Ltr[:, :, ki].shape)
                bw = int(np.argmax(Ltr[:, -1, ki]))
                ch.append(dict(fold=f, K=K, beta_factor=MC_BF[bi], rho=MC_RHO[ri], walk_beta_factor=MC_BF[bw]))
                for i in np.where(te & sc)[0]:
                    L, T = R[(int(i), f)]
                    LL[(f"C-{K}", i)], T5[(f"C-{K}", i)] = L[bi, ri, ki], T[bi, ri, ki]
                    LL[(f"walk-{K}", i)], T5[(f"walk-{K}", i)] = L[bw, -1, ki], T[bw, -1, ki]
        pd.DataFrame(ch).to_csv(os.path.join(out, "mcmc_choices.csv"), index=False)

    names = sorted(set(n for n, _ in LL))
    test_idx = np.where(np.any(tests, axis=0) & sc)[0]
    il = pd.DataFrame({n: [LL.get((n, i), np.nan) for i in test_idx] for n in names}, index=rows[test_idx])
    t5 = pd.DataFrame({n: [T5.get((n, i), np.nan) for i in test_idx] for n in names}, index=rows[test_idx])
    il.index.name = "csv_row"
    il.to_csv(os.path.join(out, "item_ll.csv")); t5.to_csv(os.path.join(out, "item_top5.csv"))
    # 95% CI: bootstrap over leakage groups (boards), so repeated boards are not treated as independent
    grp = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index").leakage_group.reindex(il.index).to_numpy()
    ug = np.unique(grp); gi = [np.where(grp == u)[0] for u in ug]; rng = np.random.default_rng(0)
    picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(5000)]
    summ = []
    for n in names:
        d = (il[n] - il["B-inf"]).to_numpy(); bs = np.array([d[ix].mean() for ix in picks])
        summ.append(dict(model=n, ll_per_clue=il[n].mean(), top5=t5[n].mean(), diff_vs_Binf=d.mean(),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                         win_rate_vs_Binf=float((d > 0).mean()), n_test_clues=len(il)))
    summ = pd.DataFrame(summ).sort_values("ll_per_clue", ascending=False)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
