"""Can the word-vector fallback in memory be dropped? B-inf refitted on the
spec cv5 folds with three fallbacks for the eps part of q_t:
  swowsim : softmax(alpha * s_swow(c,t) + omega f(c))  (SWOW-space similarity, no word vectors)
  uniform : 1/|V| smoothing (alpha = omega = 0), eps free
  eps0    : eps fixed at 0.001 (pure SWOW, tiny floor)
  veconly : eps fixed at 0.999 (word vectors only, no SWOW)   python wc_checks/fallback_test.py veconly
Paired against B-inf (word-vector fallback) from results/spec_cv5/item_ll.csv."""
import multiprocessing as mp
from common import *
from models import SamplingSpeaker
from run_spec import splits

G = {}

class Fallback(SamplingSpeaker):
    mode = "swowsim"
    def log_q(self, item):
        if self.mode == "swowsim":
            sv = item.S_vec; item.S_vec = item.S
            try: return super().log_q(item)
            finally: item.S_vec = sv
        return super().log_q(item)

def job(arg):
    mode, f = arg
    items, te = G["items"], G["tests"][f]
    m = Fallback(G["lex"], K=np.inf, lam=5.6, beta=1.4, alpha=13.0, omega=0.0, eps=0.3, kappa=0.9,
                 seed_mode="both", retrieval="swow", listener="L0")
    m.mode = mode
    free = ["beta", "alpha", "omega", "eps", "kappa"]
    if mode == "uniform": m.p.update(alpha=0.0, omega=0.0); free = ["beta", "eps", "kappa"]
    if mode == "eps0": m.p.update(eps=0.001); free = ["beta", "kappa", "alpha", "omega"]
    if mode == "veconly": m.p.update(eps=0.999); free = ["beta", "kappa", "alpha", "omega"]
    fit(m, [it for it, t in zip(items, te) if not t], free, maxiter=150)
    out = {}
    for i in np.where(te)[0]:
        it = items[i]
        if len(it.clue_pos): out[int(G["rows"][i])] = float(m.logp(it)[it.clue_pos[0]])
    return mode, f, dict(m.p), out

def main():
    lex = Lexicon.load(space="swow")
    items, rows, _ = build_items(lex, "drop")
    G.update(lex=lex, items=items, rows=rows, tests=splits(rows, "cv5"))
    import sys
    modes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["swowsim", "uniform", "eps0"]
    jobs = [(m, f) for m in modes for f in range(5)]
    res = {}; prm = []
    with mp.get_context("fork").Pool(4) as pool:
        for mode, f, p, out in pool.imap_unordered(job, jobs):
            res.setdefault(mode, {}).update(out); prm.append(dict(mode=mode, fold=f, **p)); print(mode, f, p, flush=True)
    prev = os.path.join(OUT, "fallback_item_ll.csv")
    il = pd.read_csv(prev if os.path.exists(prev) else os.path.join(HERE, "results", "spec_cv5", "item_ll.csv"), index_col=0)
    for mode in res: il[f"B-inf_{mode}"] = pd.Series(res[mode])
    il.to_csv(os.path.join(OUT, "fallback_item_ll.csv")); pd.DataFrame(prm).to_csv(os.path.join(OUT, f"fallback_params_{'_'.join(modes)}.csv"), index=False)
    bi = np.random.default_rng(0).integers(0, len(il), (5000, len(il)))
    for c in [c for c in il.columns if c.startswith("B-inf_")] + ["no-board", "B-1"]:
        d = (il[c] - il["B-inf"]).to_numpy(); bs = d[bi].mean(1)
        print(f"{c:18s} LL {il[c].mean():.3f}  diff {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")

if __name__ == "__main__":
    main()
