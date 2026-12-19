"""Shared loading + features for the Codenames-specific utility/guesser tests (14 Dec 2026).

Data = the FINAL spec of run_spec.py (Cultural Codes 2-3 target turns, SWOW cue 'March'
case-folded, all-SWOW memory, grouped 5 folds). Nothing in the shared code is edited.

Every model here is   log P(c) = log q(c | T) + sum_j w_j f_j(c)  - log Z
with q the base memory (run_spec B-inf) and f_j utility features computed below.
"""
from __future__ import annotations
import itertools, json, os, sys
import numpy as np, pandas as pd

CM = os.environ.get("CM_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CM)
from models import SamplingSpeaker, literal_listener, logsumexp      # noqa: E402
from run_spec import build_items, splits                              # noqa: E402
from semantics import DATA, Lexicon                                   # noqa: E402

LAM = 5.6
SamplingSpeaker.fallback = "swow"


def load():
    lex = Lexicon.load(space="swow", casefold=True)
    items, rows, log = build_items(lex, "drop")
    tests = splits(rows, "cv5")
    grp = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index").leakage_group.reindex(rows).to_numpy()
    add_greens(items, rows, lex)
    return lex, items, rows, tests, grp, log


def add_greens(items, rows, lex):
    """Non-target green words still on the board (the clue file leaves them out).
    Matched from the target-selection file by (chosen targets, assassins, bystanders)."""
    ts = pd.read_csv(os.path.join(DATA, "cultural_codes_target_selection.csv"))
    cl = pd.read_csv(os.path.join(DATA, "cultural_codes_clues.csv"))
    key = {}
    for r in ts.itertuples():
        key.setdefault((r.chosen, r.assassins, r.bystanders), []).append(r.green.split("|"))
    n_ok = 0
    for it, row in zip(items, rows):
        r = cl.loc[row]
        g = key.get((r.targets, r.assassins, r.bystanders))
        it.greens = None
        if g:
            sets = {tuple(sorted(x)) for x in g}
            if len(sets) == 1 and set(it.targets) <= set(g[0]):
                it.greens = [w for w in g[0] if w not in it.targets and w in lex.idx and lex.has_vector(w)]
                it.greens_raw = len(g[0]) - len(it.targets)
                n_ok += 1
    print(f"[greens] matched {n_ok}/{len(items)} turns", flush=True)


def seq_stats(P, good, bad, n):
    """Guesser picks without replacement with probabilities ∝ P (C, m), up to n picks,
    turn ends at the first pick outside `good`.
    Returns A (C, n): A[:,k-1] = P(first k picks all in good); pb (C,): P(a `bad` word is picked in the turn)."""
    C = P.shape[0]
    A = np.zeros((C, n)); pb = np.zeros(C)
    pbad = P[:, bad].sum(1) if len(bad) else np.zeros(C)

    def rec(prob, used, chosen, depth):
        nonlocal pb
        pb += prob * pbad / np.clip(1 - used, 1e-12, None)
        if depth == n:
            return
        for g in good:
            if g in chosen:
                continue
            p2 = prob * P[:, g] / np.clip(1 - used, 1e-12, None)
            A[:, depth] += p2
            if depth + 1 < n:
                rec(p2, used + P[:, g], chosen | {g}, depth + 1)
    rec(np.ones(C), np.zeros(C), frozenset(), 0)
    return A, pb


def luce(X, delta):
    X = X + delta
    return X / X.sum(1, keepdims=True)


def features(it, lex, deltas=(0.003, 0.03)):
    """dict name -> (C,) float32 feature for one item."""
    n, a = len(it.targets), len(it.assassins)
    S = it.S.astype(np.float64)
    m = S.shape[1]
    T, Aidx, D = list(range(n)), list(range(n, n + a)), list(range(n + a, m))
    F = {}
    # ---- cosine softmax guesser (the base listener)
    P = literal_listener(S, LAM)
    A, pb = seq_stats(P, T, Aidx, n)
    F["lpw"] = np.log(np.clip(A[:, n - 1], 1e-300, None))          # base: log P(all targets first)
    F["am"] = -P[:, Aidx].sum(1)                                   # base: assassin mass on the first pick (negated)
    F["ecorr"] = A.sum(1)                                          # expected number of targets guessed before the first miss
    F["ecorr_n"] = A.sum(1) / n
    F["lp1"] = np.log(np.clip(A[:, 0], 1e-300, None))              # log P(first pick is a target)
    F["pat"] = -pb                                                 # P(assassin picked at some point in the turn)
    F["lsafe"] = np.log(np.clip(1 - pb, 1e-6, None))               # risk-averse: log P(no assassin this turn)
    F["amax"] = -P[:, Aidx].max(1)
    # ---- raw similarity (no guesser normalisation)
    F["ssum"] = S[:, T].sum(1); F["smin"] = S[:, T].min(1); F["smean"] = S[:, T].mean(1)
    F["sAmax"] = -S[:, Aidx].max(1); F["sAmean"] = -S[:, Aidx].mean(1)
    F["sDmax"] = -S[:, D].max(1); F["sDmean"] = -S[:, D].mean(1)
    F["margin"] = S[:, T].min(1) - S[:, Aidx + D].max(1)           # weakest target minus closest wrong word
    F["marginA"] = S[:, T].min(1) - S[:, Aidx].max(1)
    # ---- associational guesser: Luce choice on SWOW strengths between clue and board word
    bids = lex.ids(it.board)
    Wcw = np.asarray(lex.W[it.cand][:, bids].todense())            # clue -> board word (what the clue brings to mind)
    Wwc = np.asarray(lex.W[bids][:, it.cand].todense()).T          # board word -> clue
    for nm, X in (("cw", Wcw), ("sym", Wcw + Wwc)):
        for d in deltas:
            Pa = luce(X, d)
            Aa, pba = seq_stats(Pa, T, Aidx, n)
            F[f"lpw_{nm}{d}"] = np.log(np.clip(Aa[:, n - 1], 1e-300, None))
            F[f"am_{nm}{d}"] = -Pa[:, Aidx].sum(1)
            F[f"ecorr_{nm}{d}"] = Aa.sum(1)
            F[f"pat_{nm}{d}"] = -pba
    F["aA_cw"] = -Wcw[:, Aidx].sum(1); F["aA_sym"] = -(Wcw + Wwc)[:, Aidx].sum(1)   # raw association with any assassin
    F["aAany"] = -((Wcw + Wwc)[:, Aidx].sum(1) > 0).astype(float)
    F["aD_sym"] = -(Wcw + Wwc)[:, D].sum(1)
    F["aT_cw_sum"] = np.log(Wcw[:, T] + 1e-3).sum(1)                # backward association with the targets (log, smoothed)
    # ---- the giver's other green words put back on the board
    if getattr(it, "greens", None) is not None:
        g = it.greens
        Sg = lex.sim(it.cand, lex.ids(g)).astype(np.float64) if g else np.zeros((len(it.cand), 0))
        Sf = np.hstack([S, Sg]); Pf = literal_listener(Sf, LAM)
        G = list(range(m, m + len(g)))
        A1, pb1 = seq_stats(Pf, T, Aidx, n)                          # other greens are extra distractors
        F["lpw_gd"] = np.log(np.clip(A1[:, n - 1], 1e-300, None)); F["am_g"] = -Pf[:, Aidx].sum(1)
        A2, pb2 = seq_stats(Pf, T + G, Aidx, n)                      # any green counts as a correct guess
        F["lpw_gg"] = np.log(np.clip(A2[:, n - 1], 1e-300, None)); F["ecorr_gg"] = A2.sum(1); F["pat_gg"] = -pb2
        F["sGmax"] = Sg.max(1) if g else np.zeros(len(it.cand))
        F["sGsum"] = Sg.sum(1) if g else np.zeros(len(it.cand))
    return {k: v.astype(np.float32) for k, v in F.items()}


def base_params(f):
    """Memory parameters of the base B-inf fit for fold f (explore_memory run)."""
    p = os.environ.get("BASE_JOBS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "explore_memory", "jobs"))
    return json.load(open(os.path.join(p, f"base_{f}.json")))
