"""Models A and B + the no-board control on the team split.

Cultural Codes, 2-3 target turns only, random split with --seed (default 42)
and --test_frac (default 0.2), i.e. the agreed team split settings.
NOTE: the shuffle is numpy's (default_rng(seed).permutation). If the team split
was made with sklearn/pandas, the same seed gives different rows; pass
--test_rows FILE (one csv row index of data/cultural_codes_clues.csv per line)
to use the exact team test rows.

Models (all fitted on train only, scored on test, LL in nats per human clue,
normalised over the same legal vocabulary):
  uniform      floor
  A            exact speaker: softmax(beta U + omega freq) over the lexicon
  B-1          K = 1: free association from the targets, board ignored
  B-16         sampling speaker, compound cue, K = 16
  B-inf        same, K -> infinity (exact control with the same memory)
  no-board     q(c) * exp(beta * sum_t s(c, t)): association x target similarity,
               no distractors, no assassin, no guesser choice (13 Dec control)

    python run_team_split.py                      # ~15-25 min on 4 cores
    python run_team_split.py --drop_missing       # also drop the 125 turns with a TARGET that has
                                                  # no SWOW cue row (march, roulette, centaur,
                                                  # undertaker). --drop_missing_board drops turns
                                                  # with such a word anywhere: 775 turns, over half
    python run_team_split.py --folds 5            # 5-fold CV over all turns, ~75-90 min on 4 cores:
                                                  # (superseded by run_spec.py --final)
    python run_team_split.py --quick              # 30 s smoke test
Writes results/team_split[_clean]/ (or results/cv5[_clean]/); --quick runs go to *_quick/{summary.csv, item_ll.csv, params.csv}
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from models import ExactSpeaker, Item, SamplingSpeaker, fit, logsumexp, utility
from semantics import DATA, HERE, Lexicon

G = {}
CC_LAM = 5.6      # listener sharpness, fixed as in run_cv.py / run_baselines.py
MODELS = ["B-16", "B-inf", "A", "no-board", "B-1", "uniform"]


class NoBoard(SamplingSpeaker):
    """Memory prior x similarity to the targets. Nothing about the rest of the board."""

    def logp(self, item):
        s = self.log_q(item) + self.p["beta"] * item.S[:, :len(item.targets)].sum(1)
        return s - logsumexp(s)


def make(name, lex):
    kw = dict(seed_mode="both", retrieval="swow", listener="L0")
    if name == "A":
        m = ExactSpeaker(lex, lam=CC_LAM, beta=2.5, omega=1.0, kappa=0.5, listener="L0")
        return m, ["beta", "omega", "kappa"]
    if name == "B-1":
        return SamplingSpeaker(lex, K=1, alpha=8.0, omega=0.5, eps=0.3, **kw), ["alpha", "omega", "eps"]
    if name == "no-board":
        return NoBoard(lex, K=np.inf, beta=1.0, alpha=8.0, omega=0.5, eps=0.3, **kw), \
            ["beta", "alpha", "omega", "eps"]
    K = np.inf if name == "B-inf" else int(name.split("-")[1])
    m = SamplingSpeaker(lex, K=K, lam=CC_LAM, beta=1.0, alpha=8.0, omega=0.5, eps=0.3, kappa=0.5, **kw)
    return m, ["beta", "alpha", "omega", "eps", "kappa"]


def job(arg):
    name, f = arg
    lex, (train, test) = G["lex"], G["splits"][f]
    t = time.time()
    if name == "uniform":
        ll = [-np.log(len(it.cand)) if len(it.clue_pos) else np.nan for it in test]
        return name, f, {}, np.nan, ll, [0.0] * len(test), 0.0
    m, free = make(name, lex)
    nll = fit(m, train, free, maxiter=G["maxiter"])
    ll, top5 = [], []
    for it in test:
        if not len(it.clue_pos):
            ll.append(np.nan); top5.append(np.nan); continue
        lp = m.logp(it)
        ll.append(float(lp[it.clue_pos[0]]))
        top5.append(float((lp > lp[it.clue_pos[0]]).sum() < 5))
    return name, f, dict(m.p), nll, ll, top5, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--test_rows", default="", help="file with csv row indices to use as the test set")
    ap.add_argument("--drop_missing", action="store_true",
                    help="drop turns with a TARGET that has no SWOW cue row (125 of 1,441 turns)")
    ap.add_argument("--drop_missing_board", action="store_true",
                    help="drop turns with such a word ANYWHERE on the board (775 of 1,441 turns: more than half)")
    ap.add_argument("--folds", type=int, default=0,
                    help="K-fold CV over all turns instead of one split (e.g. 5): every scorable clue is tested once")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    G["maxiter"] = 15 if args.quick else 150
    out = os.path.join(HERE, "results", ("cv%d" % args.folds if args.folds else "team_split")
                       + ("_cleanboard" if args.drop_missing_board else "_clean" if args.drop_missing else "")
                       + ("_quick" if args.quick else ""))   # quick runs never overwrite real results
    os.makedirs(out, exist_ok=True)

    lex = G["lex"] = Lexicon.load(space="swow")
    has_row = np.asarray(lex.W.sum(1)).ravel() > 0
    df = pd.read_csv(os.path.join(DATA, "cultural_codes_clues.csv"))
    nt = df.targets.str.count(r"\|") + 1
    df = df[(nt >= 2) & (nt <= 3)]
    if args.quick:
        df = df.iloc[:200]
    items, rows, cache, n_drop = [], [], {}, 0
    for r in df.itertuples():
        it = Item(targets=r.targets.split("|"), assassins=r.assassins.split("|"),
                  bystanders=r.bystanders.split("|"), clues={str(r.clue): 1})
        if not (all(lex.has(w) for w in it.board) and all(lex.has_vector(w) for w in it.targets)):
            continue
        chk = it.board if args.drop_missing_board else it.targets if args.drop_missing else []
        if not all(has_row[lex.idx[w]] for w in chk):
            n_drop += 1
            continue
        items.append(it.prepare(lex, cache)); rows.append(r.Index)
    rows = np.array(rows)
    perm = np.random.default_rng(args.seed).permutation(len(items))
    if args.folds:
        fold_of = np.empty(len(items), int); fold_of[perm] = np.arange(len(items)) % args.folds
        tests = [fold_of == f for f in range(args.folds)]
    elif args.test_rows:
        te = set(int(x) for x in open(args.test_rows).read().split())
        tests = [np.array([r in te for r in rows])]
    else:
        is_te = np.zeros(len(items), bool)
        is_te[perm[:int(round(args.test_frac * len(items)))]] = True
        tests = [is_te]
    G["splits"] = [([it for it, t in zip(items, te) if not t], [it for it, t in zip(items, te) if t]) for te in tests]
    n_sc = sum(len(it.clue_pos) > 0 for _, test in G["splits"] for it in test)
    print(f"[data] {len(df)} turns with 2-3 targets; dropped for missing SWOW rows: {n_drop}; "
          f"kept {len(items)}; {len(tests)} split(s); train {len(G['splits'][0][0])}, "
          f"test {len(G['splits'][0][1])} per split; {n_sc} scorable test clues in all", flush=True)

    names = [m for m in args.models.split(",") if m]
    jobs = [(n, f) for f in range(len(tests)) for n in names]
    parts, prm = {n: {} for n in names}, []
    with mp.get_context("fork").Pool(min(os.cpu_count(), len(jobs))) as pool:
        for name, f, p, nll, ll, top5, secs in pool.imap_unordered(job, jobs):
            parts[name][f] = (ll, top5, nll); prm.append(dict(model=name, fold=f, train_nll=nll, **p))
            print(f"  {name:9s} fold {f} test LL/clue {np.nanmean(ll):.3f}  ({secs:.0f}s)", flush=True)
    res = {n: dict(ll=np.concatenate([parts[n][f][0] for f in range(len(tests))]),
                   top5=np.concatenate([parts[n][f][1] for f in range(len(tests))]),
                   nll=float(np.sum([parts[n][f][2] for f in range(len(tests))]))) for n in names}
    test_rows = np.concatenate([rows[te] for te in tests])

    ok = ~np.isnan(res[names[0]]["ll"])
    ref = "B-inf" if "B-inf" in res else names[0]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, ok.sum(), (5000, ok.sum()))
    summ = []
    for name in names:
        ll = res[name]["ll"][ok]; d = ll - res[ref]["ll"][ok]
        bs = d[idx].mean(1)
        summ.append(dict(model=name, ll_per_clue=ll.mean(), top5=np.nanmean(res[name]["top5"][ok]),
                         diff_vs_ref=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                         n_test_clues=int(ok.sum()), train_nll=res[name]["nll"]))
    summ = pd.DataFrame(summ).sort_values("ll_per_clue", ascending=False)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.DataFrame({n: res[n]["ll"] for n in names}, index=test_rows).to_csv(os.path.join(out, "item_ll.csv"))
    pd.DataFrame(prm).sort_values(["model", "fold"]).to_csv(os.path.join(out, "params.csv"), index=False)
    print(f"\nreference for differences: {ref}")
    print(summ.round(3).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
