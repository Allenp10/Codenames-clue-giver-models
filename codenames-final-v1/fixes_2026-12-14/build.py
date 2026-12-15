import pickle, time, numpy as np, multiprocessing as mp
import os; WORK = os.environ.get("FIXES_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_work")); os.makedirs(WORK, exist_ok=True)
import common as c
t=time.time()
lex, items, rows, tests, grp, log = c.load()
print(log, time.time()-t, flush=True)
G={}
def feat(i):
    return c.features(items[i], lex)
with mp.get_context("fork").Pool(4) as pool:
    FF = pool.map(feat, range(len(items)), chunksize=8)
print("features", time.time()-t, len(FF[0]), flush=True)
# base memory log q per fold
from models import SamplingSpeaker
LQ = {}
for f in range(5):
    bp = c.base_params(f)
    m = SamplingSpeaker(lex, K=np.inf, seed_mode="both", retrieval="swow", listener="L0", lam=c.LAM)
    m.p.update({k: bp["p"][k] for k in ("beta","alpha","omega","eps","kappa")})
    LQ[f] = [m.log_q(it).astype(np.float32) for it in items]
    # check: reproduce base test LL
    te = np.where(tests[f])[0]
    ll = [float(m.logp(items[i])[items[i].clue_pos[0]]) for i in te if len(items[i].clue_pos)]
    ref = np.mean(list(bp["ll"].values()))
    print("fold", f, "base test", np.mean(ll), "ref", ref, len(ll), flush=True)
meta = dict(rows=rows, tests=tests, grp=grp, pos=[int(it.clue_pos[0]) if len(it.clue_pos) else -1 for it in items],
            n=[len(it.targets) for it in items], has_g=[it.greens is not None for it in items],
            ng=[len(it.greens) if it.greens is not None else -1 for it in items],
            words=[(it.targets, it.assassins, it.bystanders, list(it.clues)[0], it.greens) for it in items],
            cand=[it.cand for it in items])
pickle.dump(dict(F=FF, LQ=LQ, meta=meta), open(os.path.join(WORK, "feats.pkl"),"wb"), protocol=4)
print("done", time.time()-t)
