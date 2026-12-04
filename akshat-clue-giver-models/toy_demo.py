"""Quick, readable demo of both models on one board (runs in ~2 s).

    python toy_demo.py
    python toy_demo.py --targets fish honey --assassin church

Shows: the literal guesser, Model A's top clues, what Model B retrieves on
a few runs, and how Model B's clue distribution moves as K grows.
"""
import argparse

import numpy as np

from datasets import toy_item
from models import ExactSpeaker, Item, SamplingSpeaker, literal_listener, utility
from semantics import Lexicon


def top(lex, item, logp, k=8):
    o = np.argsort(-logp)[:k]
    return ", ".join(f"{lex.words[item.cand[i]]} ({np.exp(logp[i]):.3f})" for i in o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--assassin", nargs="*")
    ap.add_argument("--space", default="swow", choices=["swow", "vec"])
    args = ap.parse_args()
    lex = Lexicon.load(space="swow" if args.space == "swow" else "vec")
    base = toy_item()
    if args.targets:
        board = base.board
        assassins = args.assassin if args.assassin is not None else base.assassins
        rest = [w for w in board if w not in args.targets and w not in assassins]
        base = Item(targets=args.targets, assassins=assassins, bystanders=rest)
    item = base.prepare(lex)
    print("targets:", item.targets, "| assassin:", item.assassins)
    print("other board words:", " ".join(item.bystanders), "\n")

    # parameters roughly at the full-data Connector fit (results/ident_fits.json)
    lam, beta, omega, kappa = 7.7, 1.3, 0.44, 0.5
    A = ExactSpeaker(lex, lam=lam, beta=beta, omega=omega, kappa=kappa)
    print("Model A (exact, softmax over", len(item.cand), "words):")
    print("  ", top(lex, item, A.logp(item)), "\n")

    c = int(A.logp(item).argmax())
    P = literal_listener(item.S, lam)[c]
    order = np.argsort(-P)[:5]
    print(f"  literal guesser given '{lex.words[item.cand[c]]}':",
          ", ".join(f"{item.board[j]} {P[j]:.2f}" for j in order), "\n")

    rng = np.random.default_rng(0)
    B = SamplingSpeaker(lex, K=16, lam=lam, beta=beta, alpha=6.3, omega=omega, kappa=kappa, eps=0.72)
    print("Model B (K=16): three simulated searches")
    U = utility(item, lam, kappa)
    for clue, cands in B.sample(item, rng, size=3, return_candidates=True):
        print(f"   retrieved: {', '.join(cands)}  ->  says '{clue}'")
    print()
    for K in (1, 4, 16, 64, np.inf):
        B.K = K
        print(f"Model B K={K}:", top(lex, item, B.logp(item), 6))
    B.seed_mode, B.K = "both", 16
    print("Model B K=16, retrieval seeded by both targets:", top(lex, item, B.logp(item), 6))


if __name__ == "__main__":
    main()
