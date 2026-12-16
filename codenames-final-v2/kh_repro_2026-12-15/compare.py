"""Compare K&H's own code, the published numbers, and our port in K&H's Experiment 1 setup.
usage: python compare.py <exp dir> <out dir>"""
import sys, json, glob, os
import numpy as np, pandas as pd
exp, out = sys.argv[1:3]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
R = {}

o = np.load(f"{out}/ours_theirwalks_logp.npz", allow_pickle=True)
A, W, B = o["alpha"], o["w"], o["budget"]
wp, clue = o["wordpair"], o["clue"]
N = len(wp)

# ---------------------------------------------------------------- their speaker_df -> array
cache = f"{out}/theirs_logp.npy"
if not os.path.exists(cache):
    T = np.full((len(A), len(W), len(B), N), np.nan)
    for f in sorted(glob.glob(f"{out}/speaker_df_chunk*.csv")):
        d = pd.read_csv(f, keep_default_na=False)
        d = d[d.prob != "NA"]
        d["prob"] = d.prob.astype(float)
        for (a, w, b), g in d.groupby(["alpha", "costweight", "cost_fn"], sort=False):
            assert len(g) == N and (g.wordpair.values == wp).all() and (g.correctedClue.values == clue).all()
            T[list(A).index(a), int(np.argmin(np.abs(W - w))), list(B).index(int(b))] = np.log(g.prob.values)
    assert not np.isnan(T).any()
    np.save(cache, T)
T = np.load(cache)

# ---------------------------------------------------------------- levels as in experiment1.Rmd
rl = pd.read_csv(f"{exp}/raw_listener.csv")
rl["wordpair"] = rl.Word1 + "-" + rl.Word2
g = rl.groupby("wordpair").agg(accuracy=("Player2.ACC", "mean"), speakerRT=("Player1.RT", "mean")).reset_index()
r = g.speakerRT.rank(method="first").values
g["Level"] = np.array(["Easy", "Medium", "Hard"])[np.floor(3 * (r - 1) / len(g)).astype(int)]
lev_rt = dict(zip(g.wordpair, g.Level))
cl = pd.read_csv(f"{exp}/cleaned.csv", keep_default_na=False)
lev_file = dict(zip(cl.wordpair, cl.Level))
assert set(wp) <= set(lev_rt), sorted(set(wp) - set(lev_rt))[:5]
L_rt = np.array([lev_rt[x] for x in wp]); L_file = np.array([lev_file[x] for x in wp])
R["n_clues"] = int(N); R["n_pairs"] = int(len(set(wp)))
R["clues_per_level_rt"] = {k: int((L_rt == k).sum()) for k in ["Easy", "Medium", "Hard"]}
R["pairs_level_rt_differs_from_file"] = int(sum(lev_rt[p] != lev_file[p] for p in set(wp)))

PUB = {  # Kumar & Hawkins (2025) Table 2: level, type -> (budget, alpha, beta, LL)
    ("Easy", "search+pragmatics"): (512, 12, .64, -2747.26), ("Easy", "no pragmatics"): (512, 10, 1, -3002.81),
    ("Easy", "no search"): (None, 8, 0, -4157.33),
    ("Medium", "search+pragmatics"): (1024, 10, .64, -4742.51), ("Medium", "no pragmatics"): (512, 8, 1, -4852.05),
    ("Medium", "no search"): (None, 6, 0, -6073.74),
    ("Hard", "search+pragmatics"): (256, 16, .64, -5189.06), ("Hard", "no pragmatics"): (256, 10, 1, -5268.15),
    ("Hard", "no search"): (None, 8, 0, -6822.93)}
TYPES = {"search+pragmatics": (W > 0) & (W < 1), "no pragmatics": W == 1, "no search": W == 0}


def best(X, mask, wmask):
    """max over the grid of the summed log-lik of clues in mask; returns LL and arg."""
    S = X[..., mask].sum(-1)                    # (A, W, B)
    S = np.where(wmask[None, :, None], S, -np.inf)
    i = np.unravel_index(np.argmax(S), S.shape)
    return float(S[i]), int(A[i[0]]), float(W[i[1]]), int(B[i[2]])


def at(X, mask, a, w, b):
    return float(X[list(A).index(a), int(np.argmin(np.abs(W - w))), list(B).index(b) if b else 0][mask].sum())


def table2(X, L, label):
    rows = []
    for (lv, ty), (pb, pa, pw, pll) in PUB.items():
        m = L == lv
        ll, a, w, b = best(X, m, TYPES[ty])
        rows.append(dict(source=label, Level=lv, type=ty, n=int(m.sum()), LL=round(ll, 2), alpha=a, beta=w,
                         budget=(b if ty != "no search" else None), LL_at_published_params=round(at(X, m, pa, pw, pb), 2),
                         pub_LL=pll, pub_alpha=pa, pub_beta=pw, pub_budget=pb))
    return pd.DataFrame(rows)


print("\n=== (1) THEIR public code (softmax over the pair's clue tokens) vs published Table 2")
t_theirs = table2(T, L_rt, "their code, clue-token softmax"); print(t_theirs.to_string(index=False))

# ---------------------------------------------------------------- (2) our speaker fed their walks
O = o["logp"]
R["ours_vs_theirs_same_walks_max_abs_logp_diff"] = float(np.abs(O - T).max())
print("\n=== (2) our port fed THEIR walk counts vs their code: max |log p difference| over",
      O.size, "values:", R["ours_vs_theirs_same_walks_max_abs_logp_diff"])

# ---------------------------------------------------------------- (3) full-vocabulary normalisation
fv = np.load(f"{out}/ours_theirwalks_fullvocab.npz", allow_pickle=True)
vocab = list(pd.read_csv(f"{exp}/model_input/vocab.csv", keep_default_na=False).Word)
vidx = {w: i for i, w in enumerate(vocab)}
boards = json.load(open(f"{exp}/boards.json")); tg = pd.read_csv(f"{exp}/targets.csv", keep_default_na=False)
pairs = list(fv["pairs"]); pidx = np.array([pairs.index(x) for x in wp]); cidx = np.array([vidx[c] for c in clue])


def full_grid(L0, cdf, drop=None):
    """log p over the full vocabulary (optionally minus words in drop[pair]) on the whole grid."""
    X = np.zeros((len(A), len(W), len(B), N))
    for p in range(len(pairs)):
        sel = np.where(pidx == p)[0]
        keep = np.ones(len(vocab), bool)
        if drop is not None:
            keep[drop[p]] = False
        for iw, w in enumerate(W):
            U = (1 - w) * L0[p][None, :] + w * cdf[p]            # (B, V)
            for ia, a in enumerate(A):
                s = a * U
                mx = s[:, keep].max(1, keepdims=True)
                lz = mx[:, 0] + np.log(np.exp(s[:, keep] - mx).sum(1))
                X[ia, iw, :, sel] = (s[:, cidx[sel]] - lz[:, None]).T
    return X


F = full_grid(fv["L0"], fv["cdf"].astype(np.float64))
np.save(f"{out}/ours_theirwalks_fullvocab_logp.npy", F.astype(np.float32))
print("\n=== (3) same model, softmax over the FULL 12,218-word vocabulary, vs published Table 2")
t_full = table2(F, L_rt, "full-vocabulary softmax"); print(t_full.to_string(index=False))
t_fullfile = table2(F, L_file, "full-vocabulary softmax, Level column of cleaned.csv")
print("\n  ... same with the Level column stored in cleaned.csv"); print(t_fullfile.to_string(index=False))
pd.concat([t_theirs, t_full, t_fullfile]).to_csv(f"{out}/table2_reproduction.csv", index=False)

# ---------------------------------------------------------------- (4) walker comparison
allm = np.ones(N, bool); anyw = np.ones(len(W), bool)
rows = []
variants = {"their walker, run 1 (their code)": F}
for v, lab, d in [("theirwalks", "their walker, run 2 (their code)", out + "2"), ("ourwalker", "our walker on their graph file", out),
                  ("ourswow", "our walker on our SWOW-EN18 file", out)]:
    f = f"{d}/ours_{v}_fullvocab.npz"
    if os.path.exists(f):
        q = np.load(f, allow_pickle=True)
        variants[lab] = full_grid(q["L0"], q["cdf"].astype(np.float64))
        if d == out:
            print(lab, ": cdf of the scored clues, corr with their run 1:",
                  round(float(np.corrcoef(q["cdf"][pidx, :, cidx].ravel(), fv["cdf"][pidx, :, cidx].ravel())[0, 1]), 5))
T_tok, T = T, F
pubsel = [(lv, PUB[(lv, "search+pragmatics")]) for lv in ["Easy", "Medium", "Hard"]]
for lab, X in variants.items():
    tot_pub = sum(at(X, L_rt == lv, pa, pw, pb) for lv, (pb, pa, pw, _) in pubsel)
    ll, a, w, b = best(X, allm, anyw)
    per = np.concatenate([X[list(A).index(pa), int(np.argmin(np.abs(W - pw))), list(B).index(pb)][L_rt == lv] for lv, (pb, pa, pw, _) in pubsel])
    ref = np.concatenate([T[list(A).index(pa), int(np.argmin(np.abs(W - pw))), list(B).index(pb)][L_rt == lv] for lv, (pb, pa, pw, _) in pubsel])
    rows.append(dict(walks=lab, LL_at_published_params=round(tot_pub, 2), per_clue=round(tot_pub / N, 4),
                     diff_vs_their_run1=round(tot_pub - sum(at(T, L_rt == lv, pa, pw, pb) for lv, (pb, pa, pw, _) in pubsel), 2),
                     per_clue_corr=round(float(np.corrcoef(per, ref)[0, 1]), 5), per_clue_mean_abs_diff=round(float(np.abs(per - ref).mean()), 4),
                     per_clue_max_abs_diff=round(float(np.abs(per - ref).max()), 3),
                     pooled_best_LL=round(ll, 2), pooled_best=f"a={a} w={w} B={b}",
                     sum_level_best=round(sum(best(X, L_rt == lv, TYPES['search+pragmatics'])[0] for lv in ["Easy", "Medium", "Hard"]), 2),
                     grid_max_abs_total_diff=round(float(np.abs(X.sum(-1) - T.sum(-1)).max()), 2)))
t_walk = pd.DataFrame(rows); t_walk.to_csv(f"{out}/walker_comparison.csv", index=False)
T = T_tok
print("\n=== (4) walk term: their walker vs ours (full-vocabulary softmax, published Table 2 parameters per level)")
print(t_walk.to_string(index=False))

# ---------------------------------------------------------------- (5) what each formulation choice is worth
print("\n=== (5) effect of each formulation choice (their walks; LL per clue, N = %d)" % N)
# type-level softmax: derive from token-level U via full-vocab arrays
def types_grid():
    X = np.zeros((len(A), len(W), len(B), N))
    L0, cdf = fv["L0"], fv["cdf"].astype(np.float64)
    for p in range(len(pairs)):
        sel = np.where(pidx == p)[0]; ty = np.unique(cidx[sel])
        for iw, w in enumerate(W):
            U = (1 - w) * L0[p][None, :] + w * cdf[p]
            for ia, a in enumerate(A):
                s = a * U; mx = s[:, ty].max(1, keepdims=True)
                lz = mx[:, 0] + np.log(np.exp(s[:, ty] - mx).sum(1))
                X[ia, iw, :, sel] = (s[:, cidx[sel]] - lz[:, None]).T
    return X
TY = types_grid()
rows = []
for lab, X in [("clue tokens of the pair (their public code)", T), ("distinct clues of the pair (types)", TY),
               ("full vocabulary, 12,218 words (matches published table)", F)]:
    ll, a, w, b = best(X, allm, anyw)
    lv = sum(best(X, L_rt == k, anyw)[0] for k in ["Easy", "Medium", "Hard"])
    pp = np.array([best(X, wp == p, anyw)[0] for p in pairs]).sum()
    rows.append(dict(response_space=lab, pooled_fit_LL=round(ll, 2), per_clue=round(ll / N, 3), pooled_params=f"a={a} w={w} B={b}",
                     per_level_fit_LL=round(lv, 2), per_level_per_clue=round(lv / N, 3), per_pair_fit_per_clue=round(pp / N, 3),
                     uniform_per_clue=None))
t_space = pd.DataFrame(rows)
n_tok = pd.Series(wp).map(pd.Series(wp).value_counts()).values
n_typ = pd.Series(wp).map(pd.DataFrame({"p": wp, "c": clue}).groupby("p").c.nunique()).values
t_space["uniform_per_clue"] = [round(float(-np.log(n_tok).mean()), 3), round(float(-np.log(n_typ).mean()), 3),
                               round(-np.log(len(vocab)), 3)]
t_space.to_csv(f"{out}/response_space_effect.csv", index=False); print(t_space.to_string(index=False))

# top-5 in the full vocabulary at the pooled full-vocab fit
ll, a, w, b = best(F, allm, anyw)
L0, cdf = fv["L0"], fv["cdf"].astype(np.float64)
rk = np.zeros(N, int)
for p in range(len(pairs)):
    sel = np.where(pidx == p)[0]
    U = (1 - w) * L0[p] + w * cdf[p][list(B).index(b)]
    rk[sel] = (U[None, :] > U[cidx[sel]][:, None]).sum(1)
R["fullvocab_pooled"] = dict(LL=ll, per_clue=ll / N, alpha=a, w=w, budget=b, top5=float((rk < 5).mean()), median_rank=float(np.median(rk) + 1))
R["published_total_search_pragmatics"] = sum(v[3] for k, v in PUB.items() if k[1] == "search+pragmatics")
R["published_per_clue_if_2148"] = R["published_total_search_pragmatics"] / N

# per-pair best parameters vs their example_params.csv (from their own speaker_df)
ex = pd.read_csv(f"{exp}/model_input/example_params.csv").drop_duplicates("wordpair")
rows = []
for _, e in ex.iterrows():
    m = wp == e.wordpair
    if not m.any():
        m = wp == "-".join(e.wordpair.split("-")[::-1])
    for lab, X in [("tokens", T), ("full", F)]:
        ll, a, w, b = best(X, m, anyw)
        rows.append(dict(wordpair=e.wordpair, space=lab, their_file=f"a={e.alpha} B={e.cost_fn} w={e.costweight}",
                         rerun=f"a={a} B={b} w={w}", LL_rerun_best=round(ll, 2),
                         LL_at_file_params=round(at(X, m, int(e.alpha), float(e.costweight), int(e.cost_fn)), 2)))
t_ex = pd.DataFrame(rows); t_ex.to_csv(f"{out}/example_params_check.csv", index=False)
print("\n=== (6) per-pair best parameters: their example_params.csv vs this rerun"); print(t_ex.to_string(index=False))
json.dump(R, open(f"{out}/summary.json", "w"), indent=1); print(json.dumps(R, indent=1))
