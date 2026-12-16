from stage1 import *
import os; WORK = os.environ.get("FIXES_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_work")); os.makedirs(WORK, exist_ok=True)
import pickle
# 1) dose-response of the full-board gain by number of other greens, and per fold
IL = pd.read_csv("stage1_item_ll.csv")
ng = np.array(M["ng"])[sc]; nt = np.array(M["n"])[sc]
d = (IL["greens-as-distractors"] - IL["base"]).to_numpy()
fold = np.zeros(N, int)
for f in range(5): fold[tests[f]] = f
fold = fold[sc]
print("per fold gain:", [round(d[fold == f].mean(), 3) for f in range(5)])
print("other greens on board: distribution", np.bincount(ng))
for lo, hi in ((0, 1), (2, 3), (4, 5), (6, 7)):
    k = (ng >= lo) & (ng <= hi); print(f"  greens {lo}-{hi}: n={k.sum()} gain={d[k].mean():+.3f}")
print("corr(gain, n greens)", np.corrcoef(d, ng)[0, 1])
print("by n targets:", {int(n): (int((nt == n).sum()), round(d[nt == n].mean(), 3)) for n in (2, 3)})
# 2) model-free: is the human clue further from assassins than from neutral words / other greens?
D = pickle.load(open(os.path.join(WORK, "feats.pkl"), "rb")); FF = D["F"]
pos = np.array(M["pos"])
h = lambda nm: np.array([FF[i][nm][pos[i]] for i in np.where(sc)[0]])
print("human clue: closest assassin sim %.3f | closest neutral %.3f | mean assassin %.3f | mean neutral %.3f | closest other green %.3f | weakest target %.3f" % (
    -h("sAmax").mean(), -h("sDmax").mean(), -h("sAmean").mean(), -h("sDmean").mean(), h("sGmax").mean(), h("smin").mean()))
# expectation of the same statistics under the board-blind (no-board) model, held-out
def expect(feats_model, stat):
    out = np.full(N, np.nan)
    for f in range(5):
        w, _, idx = fit_eval(feats_model, f)
        lp, P = ll_items(OFF[f][idx], [X[n][idx] for n in feats_model], w)
        out[idx] = (P * X[stat][idx]).sum(1)
    return out[sc]
rng = np.random.default_rng(0)
g = grp[sc]; ug = np.unique(g); gi = [np.where(g == u)[0] for u in ug]
def ci(x):
    bs = [x[np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))])].mean() for _ in range(2000)]
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
for stat, lab in (("sAmax", "closest assassin sim"), ("sAmean", "mean assassin sim"), ("sDmax", "closest neutral sim"), ("sGmax", "closest other-green sim"), ("am", "assassin first-pick prob")):
    sign = 1 if stat == "sGmax" else -1
    hv = sign * h(stat)
    for mod, lab2 in ((["ssum"], "board-blind model"), ([], "memory only")):
        ev = sign * expect(mod, stat)
        m_, lo, hi = ci(hv - ev)
        print(f"{lab:28s} human {hv.mean():.4f}  {lab2} expects {ev.mean():.4f}  diff {m_:+.4f} [{lo:+.4f},{hi:+.4f}]")
