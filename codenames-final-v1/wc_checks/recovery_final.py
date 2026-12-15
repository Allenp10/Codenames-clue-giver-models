"""Model and parameter recovery for the FINAL configuration (run_spec.py --final):
SWOW-only memory, case-folded SWOW, complete boards, incl. the richer-memory model B+.

Model recovery: simulate one clue per scorable turn (568) from each model at its
official-train fit, fit every model to each simulated data set, pick the winner by AIC/BIC.
Parameter recovery (B+): simulate at random parameters around the fit, refit everything.

    WC_MEMORY=final python wc_checks/recovery_final.py      # ~80 min on 4 cores, resumable
Writes results/wc_checks_final/{model_recovery.csv, param_recovery.csv, recovery_jobs/}
"""
import copy, json, multiprocessing as mp, time
from common import *
import explore_memory as em

assert MEM == "final", "run with WC_MEMORY=final"
G = {}
# name -> (kind, variant or model name, n free parameters)
MODELS = {"B+": ("rich", "back+two", 7), "B+ no-board": ("rich", "nb-back+two", 6), "B-inf": ("rich", "base", 5),
          "no-board": ("rich", "nb", 4), "A": ("std", "A", 3), "B-1": ("std", "B-1", 3), "K&H": ("kh", "K&H", 3)}
SRC = {"B+": "rich:back+two", "B+ no-board": "rich:nb-back+two", "B-inf": "B-inf", "no-board": "no-board", "A": "A", "B-1": "B-1", "K&H": "K&H"}
JOBS = os.path.join(OUT, "recovery_jobs")


def build(name, p):
    kind, var, _ = MODELS[name]
    if kind == "rich":
        m, free = em.make_rich(var, G["lex"])
        m.p.update({k: float(v) for k, v in p.items() if k in m.p})
        return m, free
    if kind == "kh":
        return model_at("K&H", G["lex"], p), None
    return model_at(var, G["lex"], p), free_params(var, G["lex"])


def gen_job(arg):
    name, p, seed = arg
    rng = np.random.default_rng(seed); m, _ = build(name, p); out = []
    for it in G["items"]:
        lp = m.logp(it); pr = np.exp(lp - logsumexp(lp)); out.append(int(rng.choice(len(pr), p=pr / pr.sum())))
    return out


def fit_job(arg):
    key, name, start = arg
    path = os.path.join(JOBS, f"{key.replace('|', '_').replace(' ', '')}__{name.replace(' ', '').replace('&', 'and')}.json")
    if os.path.exists(path):
        return json.load(open(path))
    data = []
    for it, c in zip(G["items"], G["sims"][key]):
        n = copy.copy(it); n.clue_pos = np.array([c]); n.clue_w = np.array([1.0]); data.append(n)
    t = time.time(); m, free = build(name, start); kind = MODELS[name][0]
    if kind == "rich":
        nll, _ = em.fit_fast(m.p, free, em.pack(data), m.umode, 300)
        z = np.array([0.0, m.p["gb"], m.p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
        p = {**{k: m.p[k] for k in free}, "w_back": w[1], "w_two": w[2]}
    elif kind == "kh":
        nll = kh.fit_grid(m, data); p = dict(m.p)
    else:
        nll = fit(m, data, free, maxiter=150); p = {k: m.p[k] for k in free}
    res = dict(data=key, fit=name, nll=float(nll), secs=time.time() - t, **{f"hat_{k}": float(v) for k, v in p.items()})
    json.dump(res, open(path, "w"))
    return res


def main():
    os.makedirs(JOBS, exist_ok=True)
    reps, nsets = 2, 8
    lex, items, rows, test = load()
    items = [it for it in items if len(it.clue_pos)]
    P = params(); P = {n: P[s] for n, s in SRC.items()}
    em.G["lex"] = lex; G.update(lex=lex, items=items)
    print(len(items), "turns per simulated data set", flush=True)
    rng = np.random.default_rng(2026)
    gens = [(f"M|{n}|{r}", n, P[n]) for n in MODELS for r in range(reps)]
    truths = {}
    for j in range(nsets):
        p = dict(P["B+"])
        p["beta"] *= np.exp(rng.uniform(np.log(0.5), np.log(2))); p["kappa"] = rng.uniform(0.0, 3.0)
        p["gb"], p["g2"] = rng.uniform(-2.8, -0.6), rng.uniform(-2.8, -0.6)
        z = np.array([0.0, p["gb"], p["g2"]]); w = np.exp(z - z.max()); w /= w.sum()
        truths[f"P|B+|{j}"] = dict(beta=p["beta"], kappa=p["kappa"], w_back=w[1], w_two=w[2])
        gens.append((f"P|B+|{j}", "B+", p))
    simf = os.path.join(JOBS, "sims.json")
    if os.path.exists(simf):
        G["sims"] = json.load(open(simf))
    else:
        with mp.get_context("fork").Pool(4) as pool:
            sims = pool.map(gen_job, [(n, p, 100 + i) for i, (_, n, p) in enumerate(gens)])
        G["sims"] = {k: s for (k, _, _), s in zip(gens, sims)}; json.dump(G["sims"], open(simf, "w"))
    print("simulated", len(G["sims"]), "data sets", flush=True)
    jobs = [(k, f, P[f]) for k, n, _ in gens if k.startswith("M|") for f in MODELS] + [(k, "B+", P["B+"]) for k in truths]
    jobs.sort(key=lambda j: (not j[0].startswith("P|"), MODELS[j[1]][0] != "rich"))
    res = []
    with mp.get_context("fork").Pool(4) as pool:
        for r in pool.imap_unordered(fit_job, jobs):
            res.append(r); print(f"  {r['data']:18s} fit {r['fit']:12s} nll {r['nll']:9.1f} ({r['secs']:.0f}s)", flush=True)
    res = pd.DataFrame(res); n = len(items)
    mr = res[res.data.str.startswith("M|")].copy(); mr["gen"] = mr.data.str.split("|").str[1]
    mr["k"] = mr.fit.map(lambda x: MODELS[x][2]); mr["AIC"] = 2 * mr.nll + 2 * mr.k; mr["BIC"] = 2 * mr.nll + mr.k * np.log(n)
    mr.to_csv(os.path.join(OUT, "model_recovery.csv"), index=False)
    pr = res[res.data.str.startswith("P|")].copy()
    for k, t in truths.items():
        for q, v in t.items():
            pr.loc[pr.data == k, f"true_{q}"] = v
    pr.to_csv(os.path.join(OUT, "param_recovery.csv"), index=False)
    for crit in ["AIC", "BIC"]:
        win = mr.loc[mr.groupby("data")[crit].idxmin()]; print(crit); print(pd.crosstab(win.gen, win.fit))
    for q in ["beta", "kappa", "w_back", "w_two"]:
        print(q, "r =", round(float(np.corrcoef(pr[f"true_{q}"], pr[f"hat_{q}"])[0, 1]), 3))


if __name__ == "__main__":
    main()
