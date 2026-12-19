"""Sanity check: refit plain B∞ from its fitted values with more iterations."""
import json, os, numpy as np
from models import fit, evaluate
from run_mcmc import OUT, base_model, cc_multitarget_items
from semantics import Lexicon
lex = Lexicon.load(space="swow")
its = cc_multitarget_items(lex, n_items=600); tr, te = its[:300], its[300:]
p = json.load(open(os.path.join(OUT, "fits.json")))["cultural_codes/0"]["p"]
b = base_model(lex, p)
print("before", evaluate(b, te)["ll_per_clue"])
nll = fit(b, tr, ("beta", "alpha", "omega", "eps", "kappa"), maxiter=150)
print("after", nll, evaluate(b, te)["ll_per_clue"], b.p)
