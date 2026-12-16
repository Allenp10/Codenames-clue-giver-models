import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import sys, pickle, numpy as np, pandas as pd
tag = sys.argv[1] if len(sys.argv) > 1 else "50000_best"
P = pickle.load(open(f"prep_{tag}.pkl", "rb")); IT = P["items"]; R = pickle.load(open(f"res_{tag}.pkl", "rb")); words = P["words"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 60)
CM = ROOT
il = pd.read_csv(CM + "/results/spec_cv5_final/item_ll.csv", index_col=0)
lab = pd.read_csv(os.path.join(HERE, "..", "14_error_analysis", "excluded_labelled.csv"), keep_default_na=False).set_index("row")
D = pd.DataFrame([{k: d[k] for k in ("row", "fold", "group", "n", "clue", "targets", "scorable", "pos_w", "added")} for d in IT])
D["type"] = D.row.map(lab.type).fillna("scored"); D["n_dir"] = D.row.map(lab.n_dir)
D["freq_w"] = [d["fw"][d["pos_w"]] if d["pos_w"] >= 0 else np.nan for d in IT]
D["Bplus"] = D.row.map(il["rich:back+two"]); D["A_swow"] = D.row.map(il["A"]); D["uniform"] = D.row.map(il["uniform"])
MAIN = "mean sim + guesser (B-inf with vector memory)"
rng = np.random.default_rng(0)
def ci(x, g, B=4000):
    x = np.asarray(x, float); ug, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, x); c = np.bincount(inv)
    b = rng.integers(0, len(ug), (B, len(ug)))
    m = s[b].sum(1) / c[b].sum(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])
sc = D.scorable.to_numpy()
print("=== NARROW: same legal candidates as B+ (SWOW lexicon), 568 scored clues, 5-fold held-out ===")
rows = []
for name, r in R["n"].items():
    rows.append(dict(model=name, ll=np.nanmean(r["ll"][sc]), med_rank=np.nanmedian(r["rank"][sc]), top5=np.mean(r["rank"][sc] <= 5), top100=np.mean(r["rank"][sc] <= 100)))
for m in ("Bplus", "A_swow", "uniform"):
    rows.append(dict(model=m, ll=D[m][sc].mean()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
D["E_n"] = R["n"][MAIN]["ll"]
print("B+ minus embedding (main), group bootstrap:", np.round(ci((D.Bplus - D.E_n)[sc], D.group[sc]), 3))
print("embedding (main) minus uniform:", np.round(ci((D.E_n - D.uniform)[sc], D.group[sc]), 3))
print("A(SWOW space) minus embedding guesser:", np.round(ci((D.A_swow - R["n"]["guesser (Model A in vector space)"]["ll"])[sc], D.group[sc]), 3))
print("share of scored clues where embedding beats B+: %.3f" % (D.E_n > D.Bplus)[sc].mean())

print("\n=== WIDE: %d-word candidates ===" % len(words))
cov = (D.pos_w >= 0).to_numpy(); ex = ~sc & cov
rows = []
for name, r in R["w"].items():
    ch = -np.log(r["ncand"])
    for lab_, m in (("scored", sc), ("excluded", ex)):
        rows.append(dict(model=name, set=lab_, n=int(m.sum()), ll=r["ll"][m].mean(), chance=ch[m].mean(), gain=(r["ll"] - ch)[m].mean(), med_rank=np.median(r["rank"][m]),
                         med_pct=100 * np.median(r["rank"][m] / r["ncand"][m]), top5=np.mean(r["rank"][m] <= 5), top100=np.mean(r["rank"][m] <= 100), top1000=np.mean(r["rank"][m] <= 1000)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
r = R["w"][MAIN]; D["E_w"] = r["ll"]; D["rank_w"] = r["rank"]; D["gain_w"] = r["ll"] + np.log(r["ncand"])
r0 = R["w"]["mean sim, no frequency"]; D["rank_sim"] = r0["rank"]; D["ll_sim"] = r0["ll"]
rg = R["w"]["guesser (Model A in vector space)"]; D["rank_g"] = rg["rank"]; D["ll_g"] = rg["ll"]
print("scored LL (main) CI", np.round(ci(D.E_w[sc], D.group[sc]), 3), " excluded CI", np.round(ci(D.E_w[ex], D.group[ex]), 3))
print("coverage of excluded:", ex.sum(), "of", (~sc).sum(), "; uncovered:", sorted(D.clue[~sc & ~cov]))
print("\nby type (main model):")
g = D[cov].groupby("type").agg(n=("clue", "size"), ll=("E_w", "mean"), gain=("gain_w", "mean"), med_rank=("rank_w", "median"), top100=("rank_w", lambda x: (x <= 100).mean()),
                               top1000=("rank_w", lambda x: (x <= 1000).mean()), med_rank_simonly=("rank_sim", "median"), med_rank_guesser=("rank_g", "median"), freq_z=("freq_w", "mean"),
                               swow_link=("n_dir", lambda x: (x > 0).mean()))
tot = D[~sc].groupby("type").size(); g["n_all"] = tot
print(g.round(2).to_string())
# frequency control: scored clues in the same frequency range as excluded ones
print("\nfrequency control: mean freq z scored %.2f, excluded %.2f" % (D.freq_w[sc].mean(), D.freq_w[ex].mean()))
S = D[sc]; X = D[ex]
b = np.polyfit(S.freq_w, S.E_w, 1); print("scored: LL ~ %.2f + %.2f * freq ; predicted LL for excluded at their freq %.3f vs actual %.3f" % (b[1], b[0], np.polyval(b, X.freq_w).mean(), X.E_w.mean()))
b2 = np.polyfit(S.freq_w, S.ll_sim, 1); print("sim-only model: predicted %.3f vs actual %.3f (scored mean %.3f)" % (np.polyval(b2, X.freq_w).mean(), X.ll_sim.mean(), S.ll_sim.mean()))
q = S.freq_w.quantile([0, .25, .5, .75, 1]).to_numpy()
for lo, hi in zip(q[:-1], q[1:]):
    a = S[(S.freq_w >= lo) & (S.freq_w <= hi)]; x = X[(X.freq_w >= lo) & (X.freq_w <= hi)]
    print("freq band [%.2f, %.2f]: scored n=%d LL %.2f rank %d | excluded n=%d LL %.2f rank %s" % (lo, hi, len(a), a.E_w.mean(), a.rank_w.median(), len(x), x.E_w.mean() if len(x) else np.nan, x.rank_w.median() if len(x) else None))
x = X[X.freq_w < q[0]]; print("below scored range: excluded n=%d LL %.2f rank %s" % (len(x), x.E_w.mean(), x.rank_w.median()))
# B+ worst scored clues for comparison: how does embedding do on clues B+ misses?
miss = sc & (D.Bplus < -8).to_numpy()
print("\nscored clues B+ misses (LL<-8): n=%d, B+ %.2f, embedding narrow %.2f, wide rank median %d" % (miss.sum(), D.Bplus[miss].mean(), D.E_n[miss].mean(), D.rank_w[miss].median()))
# model's top picks per excluded turn
tops = []
for i in np.where(~sc)[0]:
    d = IT[i]
    tops.append("")
D.to_csv(f"per_clue_{tag}.csv", index=False)
print("\nexcluded clues, best to worst (main model):")
print(D[ex].sort_values("rank_w")[["targets", "clue", "type", "E_w", "rank_w", "rank_sim", "rank_g", "freq_w", "n_dir"]].round(2).to_string(index=False))
