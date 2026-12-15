"""Simple, principled extensions of the B-inf speaker, tested on held-out data
(grouped 5-fold CV, final data spec: CC 2-3 targets, case-folded SWOW, all-SWOW memory).

Memory for one target t (weights = softmax(0, gb, g2), fitted):
    m_t(c) = w_f W(t->c) + w_b Wback(c->t) + w_2 G2(t->c)
      W      forward SWOW strength (what t brings to mind)
      Wback  backward strength, P(c | t) ∝ W(c->t) (words that bring t to mind)
      G2     two steps on the symmetrised SWOW graph (associates of associates)
    q_t(c) = (1-eps) m_t(c) + eps softmax(alpha s(c,t) + omega f(c))
Combining targets (power mean, exponent r = exp(lr)):
    q(c|T) ∝ ( mean_t q_t(c)^r )^(1/r)     r -> 0: geometric mean (AND, the base model)
                                            r = 1 : arithmetic mean (OR, think of one target)
Utility variant 'un': beta * U / n_targets (same scale for 2- and 3-target turns).

    python explore_memory.py            # ~25 min on 4 cores; resumable
Writes results/explore_memory/{jobs/*.json, item_ll.csv, summary.csv, params.csv}
"""
from __future__ import annotations
import json, multiprocessing as mp, os, sys, time
import numpy as np, pandas as pd
from mcmc_speaker import AssocGraph
from models import SamplingSpeaker, fit, logsumexp, utility
from run_spec import build_items, splits
from semantics import HERE, Lexicon

G = {}
OUT = os.path.join(HERE, "results", "explore_memory")
BASE = ["beta", "alpha", "omega", "eps", "kappa"]
VARIANTS = {            # name: (extra free params, fixed overrides, utility mode)
    "base":            ([], {}, "std"),
    "arith":           ([], {"lr": 0.0}, "std"),
    "pm":              (["lr"], {"lr": -1.0}, "std"),
    "back":            (["gb"], {"gb": -1.0}, "std"),
    "two":             (["g2"], {"g2": -1.0}, "std"),
    "back+two":        (["gb", "g2"], {"gb": -1.0, "g2": -1.0}, "std"),
    "back+pm":         (["gb", "lr"], {"gb": -1.0, "lr": -1.0}, "std"),
    "back+two+pm":     (["gb", "g2", "lr"], {"gb": -1.0, "g2": -1.0, "lr": -1.0}, "std"),
    "base-un":         ([], {}, "un"),
    "nb":              ([], {}, "nb"),                      # no-board control, base memory
    "nb-back+two":     (["gb", "g2"], {"gb": -1.0, "g2": -1.0}, "nb"),
    "nb-back+two+pm":  (["gb", "g2", "lr"], {"gb": -1.0, "g2": -1.0, "lr": -1.0}, "nb"),
}


class RichSpeaker(SamplingSpeaker):
    """B-inf with the richer memory / target combination described above."""
    fallback = "swow"

    def __init__(self, lex, umode="std", **kw):
        super().__init__(lex, K=np.inf, seed_mode="both", retrieval="swow", listener="L0", **kw)
        self.p.update(gb=-np.inf, g2=-np.inf, lr=-np.inf)
        self.umode = umode

    def log_q(self, item):
        p, n = self.p, len(item.targets)
        logits = p["alpha"] * item.S[:, :n] + p["omega"] * self.lex.logfreq[item.cand][:, None]
        logits = logits - logits.max(axis=0, keepdims=True)
        qv = np.exp(logits); qv /= qv.sum(axis=0, keepdims=True)                 # (C, T)
        z = np.array([0.0, p["gb"], p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
        mem = w[0] * item.Wq.T
        if w[1] > 0: mem = mem + w[1] * item.Wb.T
        if w[2] > 0: mem = mem + w[2] * item.W2.T
        q = (1 - p["eps"]) * mem + p["eps"] * qv
        lq = np.log(np.clip(q, 1e-300, None))
        r = np.exp(p["lr"])
        if n == 1:
            out = lq[:, 0]
        elif r < 1e-3:
            out = lq.mean(axis=1)
        else:
            out = (logsumexp(r * lq, axis=1) - np.log(n)) / r
        return out - logsumexp(out)

    def logp(self, item):
        n = len(item.targets)
        if self.umode == "nb":
            s = self.log_q(item) + self.p["beta"] * item.S[:, :n].sum(1)
        else:
            u = utility(item, self.p["lam"], self.p["kappa"], "L0")
            s = self.log_q(item) + self.p["beta"] * (u / n if self.umode == "un" else u)
        return s - logsumexp(s)


def add_memory_rows(items, lex):
    """Attach item.Wb (backward) and item.W2 (two-step), (T, C), normalised over legal clues."""
    g = AssocGraph(lex)
    from scipy import sparse
    Gm = sparse.diags(1.0 / np.where(g.d > 0, g.d, 1.0)) @ g.A          # row-stochastic symmetrised graph
    Wc = lex.W.tocsc()
    cache = {}
    for it in items:
        Wb, W2 = [], []
        for t in it.targets:
            if t not in cache:
                i = lex.idx[t]
                back = np.asarray(Wc[:, i].todense()).ravel()
                two = np.asarray((Gm[i] @ Gm).todense()).ravel()
                cache[t] = (back, two)
            back, two = cache[t]
            b, w2 = back[it.cand], two[it.cand]
            Wb.append(b / max(b.sum(), 1e-300)); W2.append(w2 / max(w2.sum(), 1e-300))
        it.Wb, it.W2 = np.array(Wb, np.float32), np.array(W2, np.float32)


def make_rich(name, lex):
    extra, fixed, umode = VARIANTS[name]
    m = RichSpeaker(lex, umode=umode, lam=5.6, beta=4.0 if umode == "nb" else 1.4, alpha=13.0, omega=0.0, eps=0.3,
                    kappa=0.0 if umode == "nb" else 0.8)
    m.p.update(fixed)
    free = [k for k in BASE if not (umode == "nb" and k == "kappa")] + extra
    return m, free


# ---------------------------------------------------------------- fast batched likelihood
def pack(items):
    """Stack scorable items with the same number of targets into padded float32 arrays."""
    packs = []
    for n in (2, 3):
        sub = [it for it in items if len(it.targets) == n and len(it.clue_pos)]
        if not sub:
            continue
        C = max(len(it.cand) for it in sub); I = len(sub)
        z = lambda *sh: np.zeros(sh, np.float32)
        P = dict(n=n, S=z(I, C, n), f=z(I, C), Wq=z(I, C, n), Wb=z(I, C, n), W2=z(I, C, n), lpw=z(I, C), pa=z(I, C),
                 mask=np.zeros((I, C), bool), clue=np.array([it.clue_pos[0] for it in sub]))
        for i, it in enumerate(sub):
            c = len(it.cand); utility(it, 5.6, 0.0, "L0")
            P["S"][i, :c] = it.S[:, :n]; P["f"][i, :c] = G["lex"].logfreq[it.cand]
            P["Wq"][i, :c] = it.Wq.T; P["Wb"][i, :c] = it.Wb.T; P["W2"][i, :c] = it.W2.T
            P["lpw"][i, :c] = it._ucache[1]; P["pa"][i, :c] = it._ucache[2]; P["mask"][i, :c] = True
        P["nb"] = P["S"].sum(2)
        packs.append(P)
    return packs


def _lse(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(x - m).sum(axis=axis))


def batch_ll(packs, p, umode):
    """Per-item log-likelihood of the human clue; same maths as RichSpeaker.logp."""
    out = []
    z = np.array([0.0, p["gb"], p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
    r = float(np.exp(p["lr"])); f32 = np.float32
    for P in packs:
        n, mask = P["n"], P["mask"]
        lg = f32(p["alpha"]) * P["S"] + f32(p["omega"]) * P["f"][:, :, None]
        lg[~mask] = -np.inf
        lg -= lg.max(axis=1, keepdims=True)
        qv = np.exp(lg); qv /= qv.sum(axis=1, keepdims=True)
        mem = f32(w[0]) * P["Wq"]
        if w[1] > 0: mem = mem + f32(w[1]) * P["Wb"]
        if w[2] > 0: mem = mem + f32(w[2]) * P["W2"]
        lq = np.log(np.maximum(f32(1 - p["eps"]) * mem + f32(p["eps"]) * qv, f32(1e-37)))
        lq = lq.mean(axis=2) if r < 1e-3 else (_lse(f32(r) * lq, 2) - f32(np.log(n))) / f32(r)
        if umode == "nb":
            s = lq + f32(p["beta"]) * P["nb"]
        else:
            u = P["lpw"] - f32(p["kappa"]) * P["pa"]
            s = lq + f32(p["beta"]) * (u / n if umode == "un" else u)
        s[~mask] = -np.inf
        out.append(s[np.arange(len(s)), P["clue"]] - _lse(s, 1))
    return out


def fit_fast(p, free, packs, umode, maxiter):
    """Nelder-Mead on the batched likelihood; same transforms as models.fit."""
    from scipy.optimize import minimize
    pos, unit = {"beta", "alpha", "kappa"}, {"eps"}
    def to_x(k, v):
        if k in pos: return np.log(max(v, 1e-3))
        if k in unit: v = min(max(v, 1e-4), 1 - 1e-4); return np.log(v / (1 - v))
        return v
    def unpack(x):
        for k, v in zip(free, x):
            p[k] = float(np.exp(v)) if k in pos else float(1 / (1 + np.exp(-v))) if k in unit else float(v)
    def f(x):
        unpack(x); return -float(sum(a.sum(dtype=np.float64) for a in batch_ll(packs, p, umode)))
    x0 = np.array([to_x(k, p[k]) for k in free])
    simplex = np.vstack([x0] + [x0 + 0.5 * np.eye(len(x0))[i] for i in range(len(x0))])
    res = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-2, initial_simplex=simplex))
    unpack(res.x)
    return res.fun, dict(nit=int(res.nit), converged=bool(res.success))


def job(arg):
    name, f = arg
    path = os.path.join(OUT, "jobs", f"{name}_{f}.json")
    if os.path.exists(path):
        return json.load(open(path))
    items, te = G["items"], G["tests"][f]
    m, free = make_rich(name, G["lex"])
    p, umode = m.p, m.umode
    tr = pack([it for it, t in zip(items, te) if not t])
    t0 = time.time()
    n1, _ = fit_fast(p, free, tr, umode, 250)
    n2, info = fit_fast(p, free, tr, umode, 100)       # restart from the optimum: convergence check
    test = [i for i in np.where(te)[0] if len(items[i].clue_pos)]
    ll = {}
    for n in (2, 3):
        idx = [i for i in test if len(items[i].targets) == n]
        if idx:
            v = batch_ll(pack([items[i] for i in idx]), p, umode)[0]
            ll.update({int(G["rows"][i]): float(x) for i, x in zip(idx, v)})
    z = np.array([0.0, p["gb"], p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
    res = dict(name=name, fold=f, nll_first=n1, nll=n2, secs=time.time() - t0, ll=ll, **info,
               p={**{k: p[k] for k in free}, "w_fwd": w[0], "w_back": w[1], "w_two": w[2], "r": float(np.exp(p["lr"]))})
    json.dump(res, open(path, "w"))
    return res


def main():
    os.makedirs(os.path.join(OUT, "jobs"), exist_ok=True)
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VARIANTS)
    lex = G["lex"] = Lexicon.load(space="swow", casefold=True)
    items, rows, log = build_items(lex, "drop")
    add_memory_rows(items, lex)
    G.update(items=items, rows=rows, tests=splits(rows, "cv5"))
    print("[data]", log, flush=True)
    jobs = [(n, f) for n in names for f in range(5)]
    with mp.get_context("fork").Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(f"  {r['name']:16s} fold {r['fold']}: test {np.mean(list(r['ll'].values())):.3f}  nll {r['nll_first']:.1f}->{r['nll']:.1f} ({r['secs']:.0f}s)", flush=True)
    report()


def report():
    R = [json.load(open(os.path.join(OUT, "jobs", f))) for f in sorted(os.listdir(os.path.join(OUT, "jobs")))]
    il = pd.DataFrame({n: pd.Series({int(k): v for r in R if r["name"] == n for k, v in r["ll"].items()}) for n in sorted(set(r["name"] for r in R))})
    il = il.dropna(axis=1); il.index.name = "csv_row"; il.to_csv(os.path.join(OUT, "item_ll.csv"))
    pd.DataFrame([dict(name=r["name"], fold=r["fold"], nll_first=r["nll_first"], nll=r["nll"], **r["p"]) for r in R]).to_csv(os.path.join(OUT, "params.csv"), index=False)
    from semantics import DATA
    grp = pd.read_csv(os.path.join(DATA, "team_split", "rows.csv")).set_index("original_index").leakage_group.reindex(il.index).to_numpy()
    ug = np.unique(grp); gi = [np.where(grp == u)[0] for u in ug]; rng = np.random.default_rng(0)
    picks = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(4000)]
    out = []
    for n in il.columns:
        d = (il[n] - il["base"]).to_numpy(); bs = [d[ix].mean() for ix in picks]
        out.append(dict(model=n, ll_per_clue=il[n].mean(), diff_vs_base=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n=len(il)))
    s = pd.DataFrame(out).sort_values("ll_per_clue", ascending=False); s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    report() if len(sys.argv) > 1 and sys.argv[1] == "report" else main()
