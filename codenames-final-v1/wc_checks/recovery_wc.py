"""W&C rules 5 and 6 on the team-spec data.

Model recovery (rule 6): for each generating model (at its team-train fit),
simulate ONE clue per scorable turn on the real boards (same size as the human
data), fit every candidate model to the simulated clues, and record which model
wins by AIC and BIC. Repeated --reps times. Gives the confusion matrix
P(fit wins | generator) and the inversion matrix P(generator | fit wins).

Parameter recovery (rule 5): simulate from B-inf, no-board and A at random
parameter values around the fitted ones, refit all free parameters, compare.

    python wc_checks/recovery_wc.py --reps 2      # ~1 h on 4 cores
Writes results/wc_checks/model_recovery.csv, param_recovery.csv
"""
import argparse, copy, multiprocessing as mp, time
from common import *
from mcmc_speaker import AssocGraph, MCMCSpeaker
from models import SamplingSpeaker

G = {}
NPAR = {"A": 3, "B-1": 3, "B-16": 5, "B-inf": 5, "no-board": 4, "K&H": 3}


def gen_dist(name, it, p):
    if name == "C-64":
        b = SamplingSpeaker(G["lex"], K=np.inf, seed_mode="both", retrieval="swow", listener="L0")
        b.p.update({k: p["binf"][k] for k in ("lam", "alpha", "omega", "kappa", "eps")}); b.p["beta"] = p["binf"]["beta"] * p["bf"]
        r = MCMCSpeaker(G["lex"], G["g"], base=b).forward_multi(it, [64], [p["rho"]])[p["rho"]][64]
        r = np.clip(r, 0, None); return r / r.sum()
    lp = model_at(name, G["lex"], p).logp(it)
    return np.exp(lp - logsumexp(lp))


def gen_job(arg):
    name, p, seed = arg
    rng = np.random.default_rng(seed)
    return [int(rng.choice(len(it.cand), p=gen_dist(name, it, p))) for it in G["items"]]


def simulated(choices):
    out = []
    for it, c in zip(G["items"], choices):
        n = copy.copy(it); n.clue_pos = np.array([c]); n.clue_w = np.array([1.0]); out.append(n)
    return out


def fit_job(arg):
    key, fname, start, free = arg
    data = simulated(G["sims"][key])
    t = time.time()
    if fname == "K&H":
        m = model_at("K&H", G["lex"], start); nll = kh.fit_grid(m, data)
    else:
        m = model_at(fname, G["lex"], start)
        nll = fit(m, data, free or free_params(fname, G["lex"]), maxiter=G["maxiter"])
    return key, fname, nll, dict(m.p), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--n_param_sets", type=int, default=8)
    ap.add_argument("--maxiter", type=int, default=120)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    G["maxiter"] = 10 if a.quick else a.maxiter
    lex, items, rows, test = load()
    items = [it for it in items if len(it.clue_pos)]
    if a.quick:
        items = items[:40]
    P = params()
    ch = pd.read_csv(os.path.join(SPEC, "mcmc_choices.csv")).set_index("K")
    P["C-64"] = dict(binf=P["B-inf"], K=64, rho=float(ch.loc[64, "rho"]), bf=float(ch.loc[64, "beta_factor"]))
    G.update(lex=lex, items=items, g=AssocGraph(lex))
    print(f"{len(items)} turns per simulated data set", flush=True)

    # ---- simulated data sets
    rng = np.random.default_rng(2026)
    gens = []
    for name in FIT_NAMES + ["C-64"]:
        for r in range(a.reps if name != "C-64" else 1):
            gens.append((f"M|{name}|{r}", name, P[name]))
    truths = {}
    for name, free in [("B-inf", ["beta", "alpha", "omega", "eps", "kappa"]), ("no-board", ["beta", "alpha", "omega", "eps"]),
                       ("A", ["beta", "omega", "kappa"])]:
        for j in range(a.n_param_sets):
            p = dict(P[name])
            p["beta"] *= np.exp(rng.uniform(np.log(0.5), np.log(2)))
            if "alpha" in free: p["alpha"] *= rng.uniform(0.6, 1.4)
            p["omega"] += rng.uniform(-0.3, 0.3)
            if "eps" in free: p["eps"] = rng.uniform(0.1, 0.6)
            if "kappa" in free: p["kappa"] = rng.uniform(0.0, 3.0)
            gens.append((f"P|{name}|{j}", name, p)); truths[f"P|{name}|{j}"] = (name, free, p)
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        sims = pool.map(gen_job, [(n, p, 100 + i) for i, (_, n, p) in enumerate(gens)])
    G["sims"] = {k: s for (k, _, _), s in zip(gens, sims)}
    print("simulated", len(sims), "data sets", flush=True)

    jobs = []
    for k, name, _ in gens:
        if k.startswith("M|"):
            jobs += [(k, f, P[f], None) for f in FIT_NAMES]
        else:
            jobs.append((k, name, P[name], truths[k][1]))
    jobs.sort(key=lambda j: (j[1] != "B-16", j[1] != "B-inf"))
    res = []
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for k, f, nll, p, secs in pool.imap_unordered(fit_job, jobs):
            res.append(dict(data=k, fit=f, nll=nll, **{f"hat_{q}": v for q, v in p.items()}))
            print(f"  {k:18s} fit {f:9s} nll {nll:9.1f} ({secs:.0f}s)", flush=True)
    res = pd.DataFrame(res)
    n = len(items)
    mr = res[res.data.str.startswith("M|")].copy()
    mr["gen"] = mr.data.str.split("|").str[1]
    mr["k"] = mr.fit.map(NPAR); mr["AIC"] = 2 * mr.nll + 2 * mr.k; mr["BIC"] = 2 * mr.nll + mr.k * np.log(n)
    mr.to_csv(os.path.join(OUT, "model_recovery.csv"), index=False)
    pr = res[res.data.str.startswith("P|")].copy()
    for k, (name, free, p) in truths.items():
        for q in free:
            pr.loc[pr.data == k, f"true_{q}"] = p[q]
    pr.to_csv(os.path.join(OUT, "param_recovery.csv"), index=False)
    for crit in ["AIC", "BIC"]:
        win = mr.loc[mr.groupby("data")[crit].idxmin()]
        print(crit); print(pd.crosstab(win.gen, win.fit))


if __name__ == "__main__":
    main()
