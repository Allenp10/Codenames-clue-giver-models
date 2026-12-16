"""Hand check of the final model (B+: exact K = infinity form, then K = 16) on single turns. About 1 minute, no fitting.

For each turn it prints the raw ingredients (board, SWOW associates, similarities,
what the literal guesser would pick) and then RECOMPUTES the B+ probability of the
human clue from scratch, in plain numpy written independently of the fitting code
(models.py / explore_memory.py), and compares it with the number saved by the final
run (results/spec_team_final/item_ll.csv). Parameters = the official-split fit.

    python hand_check.py                 # 3 example turns + the check on all 100 official test clues
    python hand_check.py --row 308       # one turn; row = line of cultural_codes_clues.csv (0 = first data line)
    python hand_check.py --list          # list the 100 official-split test rows you can pick from
    python hand_check.py --results results/spec_team_final    # which run's numbers to check against

B+ here is the K = infinity closed form, P(c) ∝ q(c) exp(beta U(c)), which can be recomputed
exactly. The final model samples K = 16 candidates from the same memory q and its likelihood
is a Monte Carlo estimate, so it cannot match digit for digit; the last lines of the full check
re-estimate it with an independent, larger simulation (K16_DRAWS draws per clue) and compare
with results/bplus_k16_2026-12-15/team/item_ll.csv, expecting agreement within Monte Carlo error.

Everything printed can be checked by eye against SWOW:
    grep -P "^cue\tresponse\t" -m1 ../../SWOW-EN18/strength.SWOW-EN.R123.20180827.csv
    grep -P "^pitch\t" ../../SWOW-EN18/strength.SWOW-EN.R123.20180827.csv | sort -t$'\t' -k5 -gr | head
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd

from run_spec import build_items
from semantics import HERE, Lexicon, legal_candidates

LAM = 5.6
K16_DRAWS = 20000


def softmax(x):
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


class Check:
    def __init__(self, results):
        self.lex = lex = Lexicon.load(space="swow", casefold=True)
        self.items, self.rows, self.log = build_items(lex, "drop", True)
        self.by_row = {int(r): it for r, it in zip(self.rows, self.items)}
        P = pd.read_csv(os.path.join(results, "params.csv")).set_index("model")
        self.p = {k: float(P.loc["rich:back+two", k]) for k in ["beta", "alpha", "omega", "eps", "kappa", "w_fwd", "w_back", "w_two"]}
        self.pA = {k: float(P.loc["A", k]) for k in ["beta", "omega", "kappa"]}
        self.saved = pd.read_csv(os.path.join(results, "item_ll.csv")).set_index("csv_row")
        W = lex.W.tocsr().astype(np.float64)
        A = (W + W.T).tolil(); A.setdiag(0); A = A.tocsr()
        d = np.asarray(A.sum(1)).ravel()
        from scipy import sparse
        self.W, self.Wc = W, W.tocsc()
        self.G = sparse.diags(1.0 / np.where(d > 0, d, 1.0)) @ A      # one step on the symmetrised graph

    def pieces(self, it, p=None):
        """Everything B+ needs for one turn, from the raw matrices."""
        lex, p = self.lex, p or self.p
        board = list(it.targets) + list(it.assassins) + list(it.bystanders)
        n, a = len(it.targets), len(it.assassins)
        cand = legal_candidates(lex, board)
        E = lex.E.astype(np.float64)
        S = E[cand] @ E[lex.ids(board)].T                              # cosine, (clues, board)
        f = lex.logfreq[cand].astype(np.float64)
        logq, mem = np.zeros(len(cand)), {}
        for j, t in enumerate(it.targets):
            i = lex.idx[t]
            fwd = np.asarray(self.W[i].todense()).ravel()[cand]
            back = np.asarray(self.Wc[:, i].todense()).ravel()[cand]
            two = np.asarray((self.G[i] @ self.G).todense()).ravel()[cand]
            fwd, back, two = fwd / fwd.sum(), back / back.sum(), two / two.sum()
            m = p["w_fwd"] * fwd + p["w_back"] * back + p["w_two"] * two
            qt = (1 - p["eps"]) * m + p["eps"] * softmax(p["alpha"] * S[:, j] + p["omega"] * f)
            logq += np.log(np.maximum(qt, 1e-300)) / n                 # geometric mean over targets
            mem[t] = (fwd, back, two)
        L0 = np.exp(LAM * S - (LAM * S).max(1, keepdims=True)); L0 /= L0.sum(1, keepdims=True)
        pwin = np.zeros(len(cand))
        for order in itertools.permutations(range(n)):                 # guesser picks the n targets first, any order
            pr, used = np.ones(len(cand)), np.zeros(len(cand))
            for t in order:
                pr *= L0[:, t] / (1 - used); used += L0[:, t]
            pwin += pr
        pa = L0[:, n:n + a].sum(1)
        u = np.log(np.maximum(pwin, 1e-300))
        s = logq + p["beta"] * (u - p["kappa"] * pa)
        logp = s - s.max() - np.log(np.exp(s - s.max()).sum())
        sA = self.pA["beta"] * (u - self.pA["kappa"] * pa) + self.pA["omega"] * f
        logpA = sA - sA.max() - np.log(np.exp(sA - sA.max()).sum())
        return dict(board=board, cand=cand, S=S, f=f, logq=logq - np.log(np.exp(logq).sum()), mem=mem, L0=L0,
                    pwin=pwin, pa=pa, logp=logp, logpA=logpA, bu=p["beta"] * (u - p["kappa"] * pa))

    def k16(self, folder, rows, K=16, seed=1):
        """Final model, B+ with K sampled candidates, by direct simulation: the human clue c is one of the K
        candidates, the other K - 1 are drawn from memory q, and is chosen with probability w(c) / (w(c) + sum of
        the other K - 1 weights), w = exp(beta U). P_K(c) = K q(c) E[that ratio]. Parameters = official-split fit."""
        P = pd.read_csv(os.path.join(folder, "params.csv"))
        P = P[(P.model == "B+16") & P.kept].iloc[0]
        p = {k: float(P[k]) for k in ["beta", "alpha", "omega", "eps", "kappa", "w_fwd", "w_back", "w_two"]}
        saved = pd.read_csv(os.path.join(folder, "item_ll.csv")).set_index("csv_row")["B+16"]
        rng, out = np.random.default_rng(seed), []
        for r in rows:
            it = self.by_row[r]
            X = self.pieces(it, p)
            c = [self.lex.words[i] for i in X["cand"]].index(next(iter(it.clues)))
            q, w = np.exp(X["logq"]), np.exp(X["bu"] - X["bu"].max())
            others = w[rng.choice(len(q), size=(K16_DRAWS, K - 1), p=q)].sum(1)
            out.append(np.log(K * q[c] * np.mean(w[c] / (w[c] + others))))
        return np.array(out), saved.loc[rows].to_numpy()

    def show(self, row):
        lex, it = self.lex, self.by_row[row]
        X = self.pieces(it)
        words = [lex.words[i] for i in X["cand"]]
        pos = {w: k for k, w in enumerate(words)}
        clue = next(iter(it.clues))
        n, a = len(it.targets), len(it.assassins)
        print("=" * 100)
        print(f"csv row {row}   TARGETS {it.targets}   ASSASSINS {it.assassins}")
        print(f"other board words ({len(it.bystanders)}): {' '.join(it.bystanders)}")
        print(f"board size {len(X['board'])}; legal candidate clues {len(words)}")
        print(f"HUMAN CLUE: {clue}" + ("" if clue in pos else "   (not in the vocabulary: unscorable, skipped by every model)"))
        for t in it.targets:
            fwd = X["mem"][t][0]; o = np.argsort(-fwd)[:8]
            print(f"  SWOW, what '{t}' brings to mind: " + ", ".join(f"{words[k]} {fwd[k]:.3f}" for k in o))
        top = np.argsort(-X["logp"])[:10]
        print("  B+ top 10 clues:  " + ", ".join(f"{words[k]} {np.exp(X['logp'][k]):.3f}" for k in top))
        topA = np.argsort(-X["logpA"])[:10]
        print("  A  top 10 clues:  " + ", ".join(f"{words[k]} {np.exp(X['logpA'][k]):.3f}" for k in topA))
        if clue not in pos:
            return None
        c = pos[clue]
        for j, t in enumerate(it.targets):
            fwd, back, two = X["mem"][t]
            print(f"  '{clue}' and target '{t}': forward {fwd[c]:.4f}  backward {back[c]:.4f}  two-step {two[c]:.5f}  similarity {X['S'][c, j]:.3f}")
        o = np.argsort(-X["L0"][c])[:6]
        tag = lambda k: "T" if k < n else ("ASSASSIN" if k < n + a else "-")
        print(f"  guesser hearing '{clue}' picks: " + ", ".join(f"{X['board'][k]}[{tag(k)}] {X['L0'][c, k]:.2f}" for k in o))
        print(f"  P(guesser picks exactly the targets first) = {X['pwin'][c]:.4f};  probability on assassins = {X['pa'][c]:.3f}  (chance {a / len(X['board']):.3f})")
        rank = int((X["logp"] > X["logp"][c]).sum()) + 1
        rankA = int((X["logpA"] > X["logpA"][c]).sum()) + 1
        print(f"  memory alone q('{clue}') = {np.exp(X['logq'][c]):.4f}")
        print(f"  B+: P('{clue}') = {np.exp(X['logp'][c]):.4f}, log = {X['logp'][c]:.4f}, rank {rank} of {len(words)}    |    A: log = {X['logpA'][c]:.4f}, rank {rankA}")
        out = dict(row=row, mine=X["logp"][c], mineA=X["logpA"][c])
        if row in self.saved.index:
            sv, svA = self.saved.loc[row, "rich:back+two"], self.saved.loc[row, "A"]
            out.update(saved=sv, savedA=svA)
            print(f"  saved by the final run: B+ {sv:.4f} (difference {X['logp'][c] - sv:+.5f}),  A {svA:.4f} (difference {X['logpA'][c] - svA:+.5f})")
        else:
            print("  (training row in the official split: no saved held-out number to compare)")
        return out

    def quiet(self, row):
        it = self.by_row[row]
        X = self.pieces(it)
        words = [self.lex.words[i] for i in X["cand"]]
        c = words.index(next(iter(it.clues)))
        return X["logp"][c] - self.saved.loc[row, "rich:back+two"], X["logpA"][c] - self.saved.loc[row, "A"], X["logp"][c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", type=int, nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--results", default=os.path.join(HERE, "results", "spec_team_final"))
    ap.add_argument("--no_all", action="store_true", help="skip the check over all 100 official test clues")
    a = ap.parse_args()
    C = Check(a.results)
    print("[data]", C.log)
    print("[B+ parameters, official-split fit]", {k: round(v, 4) for k, v in C.p.items()})
    test_rows = [int(r) for r in C.saved.index]
    if a.list:
        for r in test_rows:
            it = C.by_row[r]
            print(r, "|".join(it.targets), "->", next(iter(it.clues)))
        return
    for r in (a.row if a.row else test_rows[:3]):
        C.show(r)
    if not a.no_all and not a.row:
        d = np.array([C.quiet(r) for r in test_rows])
        print("=" * 100)
        print(f"ALL {len(test_rows)} official test clues, recomputed independently vs saved:")
        print(f"  B+: largest |difference| {np.abs(d[:, 0]).max():.5f} nats; mean LL/clue recomputed {d[:, 2].mean():.4f}, saved {C.saved['rich:back+two'].mean():.4f}")
        print(f"  A : largest |difference| {np.abs(d[:, 1]).max():.5f} nats")
        print("  PASS" if np.abs(d[:, :2]).max() < 5e-3 else "  FAIL: the saved numbers do not match an independent recomputation")
        k16 = os.path.join(HERE, "results", "bplus_k16_2026-12-15", "team")
        if os.path.normpath(a.results) == os.path.join(HERE, "results", "spec_team_final") and os.path.exists(k16):
            new, old = C.k16(k16, test_rows)
            print(f"Final model, B+ with K = 16 sampled candidates, re-simulated ({K16_DRAWS} draws per clue) vs saved (256 draws):")
            print(f"  mean LL/clue re-simulated {new.mean():.4f}, saved {old.mean():.4f}; "
                  f"largest |difference| on one clue {np.abs(new - old).max():.3f} nats")
            print("  PASS (within Monte Carlo error)" if abs(new.mean() - old.mean()) < 0.02 and np.abs(new - old).max() < 0.25
                  else "  FAIL: the saved B+ K = 16 numbers do not match an independent simulation")


if __name__ == "__main__":
    main()
