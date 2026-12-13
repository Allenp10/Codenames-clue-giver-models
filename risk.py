"""Risk stage: how many words does the clue-giver go for? (Cultural Codes
target-selection task; the "1.24 words per clue" question.)

For every subset T of the giver's remaining green words with |T| <= 3:
    V(T) = max_c [ E_L0[# targets guessed before the first miss | c, T]
                   − κ · L0(assassin first | c) ]
i.e. the best expected score any clue can get for that target set (exact
search; the guesser keeps guessing up to |T| times and stops at a miss).
Choice rule:
    P(T) ∝ exp( η V(T) − ρ (|T| − 1) )
η = sensitivity to expected score, ρ = extra cost per additional target
(risk aversion / effort / interface cost). ρ = 0 is a pure expected-value
chooser. Compare fits and the predicted mean number of targets with humans.

    python risk.py --n 400
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

from models import literal_listener, logsumexp
from semantics import DATA, HERE, Lexicon, legal_candidates

OUT = os.path.join(HERE, "results")


def expected_correct(P, tcols):
    """E[# of targets the guesser gets before a miss], guessing at most |T|
    times, for every clue (rows of P). Exact sum over ordered prefixes."""
    n = len(tcols)
    total = np.zeros(P.shape[0])
    for k in range(1, n + 1):
        for order in itertools.permutations(tcols, k):
            pr = np.ones(P.shape[0]); used = np.zeros(P.shape[0])
            for t in order:
                pr = pr * P[:, t] / np.clip(1 - used, 1e-12, None)
                used = used + P[:, t]
            total += pr
    return total


def board_values(lex, row, lam, max_n=3):
    green = row.green.split("|"); ass = row.assassins.split("|"); by = row.bystanders.split("|")
    board = green + ass + by
    if not all(lex.has(w) for w in board) or not all(lex.has_vector(w) for w in green):
        return None
    cand = legal_candidates(lex, board)
    P = literal_listener(lex.sim(cand, lex.ids(board)), lam)
    a_first = P[:, len(green):len(green) + len(ass)].sum(axis=1)
    subsets, ec, af = [], [], []
    for n in range(1, min(max_n, len(green)) + 1):
        for T in itertools.combinations(range(len(green)), n):
            e = expected_correct(P, list(T))
            subsets.append(T); ec.append(e); af.append(a_first)
    chosen = tuple(sorted(green.index(w) for w in row.chosen.split("|")))
    if chosen not in subsets:
        return None
    return dict(subsets=subsets, ec=np.array(ec), af=a_first, chosen=subsets.index(chosen),
                sizes=np.array([len(T) for T in subsets]))


def unpack(params, mode):
    if mode == "size_only":                       # η = 0: only |T| matters
        return 0.0, 0.0, params[0]
    eta, kappa = np.exp(params[0]), np.exp(params[1])
    return eta, kappa, (params[2] if mode == "ev_rho" else 0.0)


def nll(params, boards, mode):
    eta, kappa, rho = unpack(params, mode)
    tot = 0.0
    for b in boards:
        V = (b["ec"] - kappa * b["af"][None, :]).max(axis=1)
        s = eta * V - rho * (b["sizes"] - 1)
        tot -= s[b["chosen"]] - logsumexp(s)
    return tot


def predicted_mean_n(params, boards, mode):
    eta, kappa, rho = unpack(params, mode)
    m = []
    for b in boards:
        V = (b["ec"] - kappa * b["af"][None, :]).max(axis=1)
        s = eta * V - rho * (b["sizes"] - 1)
        p = np.exp(s - logsumexp(s)); m.append(p @ b["sizes"])
    return float(np.mean(m))


def main():
    from scipy.optimize import minimize
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--lam", type=float, default=5.6)
    args = ap.parse_args()
    lex = Lexicon.load(space="swow")
    df = pd.read_csv(os.path.join(DATA, "cultural_codes_target_selection.csv"))
    df = df[df.chosen.str.count(r"\|") < 3].sample(args.n, random_state=0)
    boards = [b for b in (board_values(lex, r, args.lam) for r in df.itertuples()) if b]
    print(f"{len(boards)} boards")
    human_n = float(np.mean([b["sizes"][b["chosen"]] for b in boards]))
    ev_opt_n = float(np.mean([b["sizes"][np.argmax(b["ec"].max(axis=1))] for b in boards]))
    res = {}
    for name, rf, x0 in (("EV only (rho=0)", "ev", [0.0, 0.0]),
                         ("size only (eta=0)", "size_only", [0.0]),
                         ("EV + rho", "ev_rho", [0.0, 0.0, 0.0])):
        if len(x0) == 1:
            r = minimize(nll, x0, args=(boards, rf), method="Nelder-Mead")
        else:
            r = minimize(nll, x0, args=(boards, rf), method="Nelder-Mead",
                         options=dict(maxiter=400, initial_simplex=np.vstack(
                             [x0] + list(np.array(x0) + np.eye(len(x0))))))
        e, k, _ = unpack(r.x, rf)
        res[name] = dict(nll=float(r.fun), eta=float(e), kappa=float(k),
                         rho=float(unpack(r.x, rf)[2]), n_params=len(x0),
                         predicted_mean_n=predicted_mean_n(r.x, boards, rf))
    out = dict(boards=len(boards), human_mean_n=human_n, ev_argmax_mean_n=ev_opt_n, fits=res,
               human_n_dist={int(k): int(v) for k, v in pd.Series([b["sizes"][b["chosen"]] for b in boards]).value_counts().items()})
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(OUT, "risk_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
