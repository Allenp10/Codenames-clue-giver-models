"""W&C rule 3 + 8: simulate clues from every model at its fitted parameters and
compare simple behavioural statistics with the human clues (posterior-predictive
checks). Everything is computed exactly from each model's choice distribution
P(c | board) over the legal vocabulary (no sampling noise), on every scorable
turn of the team-spec data, with parameters fitted on the team TRAIN rows.

    python wc_checks/ppc.py          # ~10 min on 4 cores
Writes results/wc_checks/ppc_*.csv, ppc_stats.png, ppc_examples.csv
"""
import multiprocessing as mp
from common import *
from mcmc_speaker import AssocGraph, MCMCSpeaker
from models import SamplingSpeaker

ORDER = ["Human", "B-inf", "B-16", "C-64", "no-board", "B-1", "A", "K&H", "uniform"]
RICH = os.environ.get("WC_RICH", "")               # e.g. back+two: adds the richer-memory model (final run)
if RICH:
    ORDER.insert(1, "rich:" + RICH)
G = {}


def stats(it, lex):
    """Per-candidate statistics, shape (C, n_stats)."""
    n, a = len(it.targets), len(it.assassins)
    Sv = it.S if MEM != "vec" else it.S_vec      # similarity statistics in the space the models use
    st = Sv[:, :n]
    others = Sv[:, n:]
    W = np.nan_to_num(it.Wq.T) if it.Wq is not None else np.zeros((len(it.cand), n))
    P = utility(it, 5.6, 0.0)                      # log P(L0 picks all targets first)
    return np.column_stack([
        st.mean(1),                                # mean similarity to targets
        st.min(1),                                 # weakest target
        st.max(1) - st.min(1),                     # lopsidedness
        Sv[:, n:n + a].max(1) if a else np.zeros(len(it.cand)),   # closest assassin
        st.min(1) - others.max(1),                 # margin: weakest target - closest non-target
        (W > 0).any(1).astype(float),              # forward SWOW associate of >= 1 target
        (W > 0).all(1).astype(float),              # ... of every target
        lex.logfreq[it.cand],                      # word frequency (z log)
        np.exp(P),                                 # literal guesser gets all targets first
    ])


NAMES = ["sim_mean", "sim_min", "lopsided", "assassin_sim", "margin", "assoc_any", "assoc_all", "logfreq", "p_win_L0"]
LABEL = {"sim_mean": "mean similarity to targets", "sim_min": "similarity to weakest target",
         "lopsided": "lopsidedness (max - min target sim)", "assassin_sim": "similarity to closest assassin",
         "margin": "weakest target minus closest other word", "assoc_any": "P(forward SWOW associate of >=1 target)",
         "assoc_all": "P(forward associate of every target)", "logfreq": "log word frequency (z)",
         "p_win_L0": "P(literal guesser gets all targets)"}


def dist(name, it, p, lex, g=None):
    if name.startswith("C-"):
        b = SamplingSpeaker(lex, K=np.inf, seed_mode="both", retrieval="swow", listener="L0")
        b.p.update({k: p["binf"][k] for k in ("lam", "alpha", "omega", "kappa", "eps")})
        b.p["beta"] = p["binf"]["beta"] * p["bf"]
        r = MCMCSpeaker(lex, g, base=b).forward_multi(it, [p["K"]], [p["rho"]])[p["rho"]][p["K"]]
        r = np.clip(r, 0, None); return r / r.sum()
    lp = model_at(name, lex, p).logp(it)
    return np.exp(lp - logsumexp(lp))


def job(i):
    it, lex, P = G["items"][i], G["lex"], G["P"]
    X = stats(it, lex)
    out = {"Human": X[it.clue_pos[0]]}
    D = {}
    for name in ORDER[1:]:
        pr = dist(name, it, P[name], lex, G.get("g"))
        out[name] = pr @ X
        D[name] = pr
    top = {n: [lex.words[it.cand[j]] for j in np.argsort(-D[n])[:3]] for n in D}
    hist = {n: np.histogram(X[:, 0], bins=G["bins"], weights=D[n])[0] for n in D}
    return i, out, top, hist, X[it.clue_pos[0], 0]


def main():
    lex, items, rows, test = load()
    P = params()
    ch = pd.read_csv(os.path.join(SPEC, "mcmc_choices.csv")).set_index("K")
    P["C-64"] = dict(binf=P["B-inf"], K=64, rho=float(ch.loc[64, "rho"]), bf=float(ch.loc[64, "beta_factor"]))
    P["uniform"] = {}
    G.update(lex=lex, items=items, P=P, g=AssocGraph(lex), bins=np.linspace(-0.2, 1.0, 49))
    idx = [i for i, it in enumerate(items) if len(it.clue_pos)]
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        R = pool.map(job, idx, chunksize=8)
    rec = []
    for i, out, top, hist, h in R:
        for n, v in out.items():
            rec.append(dict(turn=int(rows[i]), test=bool(test[i]), model=n, **dict(zip(NAMES, v))))
    df = pd.DataFrame(rec); df.to_csv(os.path.join(OUT, "ppc_turns.csv"), index=False)
    summ = df.groupby("model")[NAMES].mean().reindex(ORDER)
    # item-level tracking: does the model's expected statistic follow the human one across boards?
    hum = df[df.model == "Human"].set_index("turn")
    cor = {n: {s: np.corrcoef(hum[s], df[df.model == n].set_index("turn")[s].reindex(hum.index))[0, 1]
               for s in ["sim_mean", "sim_min", "margin", "p_win_L0"]} for n in ORDER[1:]}
    cor = pd.DataFrame(cor).T.add_prefix("r_turn_")
    summ = summ.join(cor)
    summ.to_csv(os.path.join(OUT, "ppc_summary.csv"))
    print(summ.round(3).to_string())
    H = {n: np.sum([r[3][n] for r in R], 0) for n in ORDER[1:]}
    hh = np.histogram([r[4] for r in R], bins=G["bins"])[0]
    pd.DataFrame({"bin_lo": G["bins"][:-1], "Human": hh, **H}).to_csv(os.path.join(OUT, "ppc_hist_sim_mean.csv"), index=False)
    # examples: 6 test boards
    rng = np.random.default_rng(3)
    ex = []
    for i, out, top, hist, h in [R[j] for j in rng.choice(len(R), 8, replace=False)]:
        it = items[i]
        ex.append(dict(targets=" + ".join(it.targets), assassins=", ".join(it.assassins),
                       human=lex.words[it.cand[it.clue_pos[0]]], **{n: ", ".join(top[n]) for n in top if n != "uniform"}))
    pd.DataFrame(ex).to_csv(os.path.join(OUT, "ppc_examples.csv"), index=False)


if __name__ == "__main__":
    main()
