"""Print simulated candidate sequences, B (independent) vs C (MCMC), on a board.

    python mcmc_traces.py                          # doctor / needle, assassin war
    python mcmc_traces.py --targets moon dragon --assassin war
Shows what each model 'thinks of' over K candidates: B jumps between
unrelated retrievals, C walks along associations (runs of related words).
"""
from __future__ import annotations

import argparse

import numpy as np

from datasets import toy_item
from mcmc_speaker import AssocGraph, MCMCSpeaker
from models import SamplingSpeaker
from semantics import Lexicon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--assassin", default=None)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    lex = Lexicon.load(space="swow")
    g = AssocGraph(lex)
    it = toy_item()
    if a.targets:
        others = [w for w in it.board if w not in a.targets and w != a.assassin]
        it.targets, it.assassins = a.targets, [a.assassin] if a.assassin else []
        it.bystanders = [w for w in others if w not in it.targets]
    it.prepare(lex)
    # Connector-ish fitted values (see results/mcmc_explore/fits.json)
    p = dict(lam=8.0, beta=1.5, alpha=8.0, omega=0.3, eps=0.3, kappa=1.0)
    b = SamplingSpeaker(lex, K=a.K, seed_mode="both", retrieval="swow", **p)
    m = MCMCSpeaker(lex, g, K=a.K, rho=a.rho, base=SamplingSpeaker(lex, K=np.inf, seed_mode="both",
                                                                  retrieval="swow", **p))
    rng = np.random.default_rng(1)
    print(f"targets {it.targets}, assassin {it.assassins}, K={a.K}, rho={a.rho}\n")
    for r in range(a.n):
        pick, cands = b.sample(it, rng, return_candidates=True)[0]
        print(f"B #{r + 1}: candidates {', '.join(cands)}  ->  says '{pick}'")
    print()
    for r in range(a.n):
        tr = m.sample_trace(it, rng)
        s = ", ".join(w if acc else f"({w})" for w, acc, _ in tr if w)
        print(f"C #{r + 1}: {s}  ->  says '{tr[-1][2]}'   [(x) = proposed, rejected]")


if __name__ == "__main__":
    main()
