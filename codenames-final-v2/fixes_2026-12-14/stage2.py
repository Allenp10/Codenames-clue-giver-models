"""Stage 2: full joint refit (memory + utility, same optimiser and restart as the base fit in
explore_memory.py) of the one change that survived the screen: the guesser sees the COMPLETE board,
i.e. the giver's other, non-target green words are put back as words the clue must not point to.
    U(c) = log P(L0's first n picks are the n targets | full board) - kappa * sum_a L0(a | c, full board)
"""
import json, os, pickle, sys, time, multiprocessing as mp, numpy as np
import os; WORK = os.environ.get("FIXES_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_work")); os.makedirs(WORK, exist_ok=True)
import common as c
from models import SamplingSpeaker, fit, logsumexp
OUT = os.path.join(WORK, "stage2"); os.makedirs(OUT, exist_ok=True)
G = {}

class FeatSpeaker(SamplingSpeaker):
    fallback = "swow"
    fa, fb = "lpw_gd", "am_g"
    def logp(self, item):
        s = self.log_q(item) + self.p["beta"] * (item.F[self.fa] + self.p["kappa"] * item.F[self.fb])   # F[am] is already negated
        return s - logsumexp(s)

VAR = {"fullboard": ("lpw_gd", "am_g"), "base-check": ("lpw", "am")}

def job(arg):
    name, f = arg
    path = f"{OUT}/{name}_{f}.json"
    if os.path.exists(path): return json.load(open(path))
    items, te = G["items"], G["tests"][f]
    train = [it for it, t in zip(items, te) if not t]
    m = FeatSpeaker(G["lex"], K=np.inf, seed_mode="both", retrieval="swow", listener="L0", lam=c.LAM, beta=1.4, alpha=13.0, omega=0.0, eps=0.3, kappa=0.8)
    m.fa, m.fb = VAR[name]
    free = ["beta", "alpha", "omega", "eps", "kappa"]
    t0 = time.time(); n1 = fit(m, train, free, maxiter=250); n2 = fit(m, train, free, maxiter=150)
    ll = {int(G["rows"][i]): float(m.logp(items[i])[items[i].clue_pos[0]]) for i in np.where(te)[0] if len(items[i].clue_pos)}
    res = dict(name=name, fold=f, nll_first=n1, nll=n2, secs=time.time() - t0, ll=ll, p={k: m.p[k] for k in free})
    json.dump(res, open(path, "w")); return res

if __name__ == "__main__":
    names = sys.argv[1].split(",")
    lex, items, rows, tests, grp, log = c.load()
    FF = pickle.load(open(os.path.join(WORK, "feats.pkl"), "rb"))["F"]
    need = {k for n in names for k in VAR[n]}
    for it, F in zip(items, FF): it.F = {k: F[k].astype(np.float64) for k in need}
    del FF
    G.update(lex=lex, items=items, rows=rows, tests=tests)
    with mp.get_context("fork").Pool(4) as pool:
        for r in pool.imap_unordered(job, [(n, f) for n in names for f in range(5)]):
            print(r["name"], r["fold"], round(np.mean(list(r["ll"].values())), 4), round(r["nll_first"], 2), round(r["nll"], 2), r["p"], int(r["secs"]), flush=True)
