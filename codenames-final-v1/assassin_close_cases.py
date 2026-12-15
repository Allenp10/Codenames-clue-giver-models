import sys, os; HERE_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE_)  # portable copy of reviews/final_2026-12-14/assassin_close_cases.py
import numpy as np, pandas as pd
from semantics import Lexicon, DATA
import run_spec, explore_memory as em
from models import utility, logsumexp
rng = np.random.default_rng(0)
lex = em.G["lex"] = Lexicon.load(space="swow", casefold=True)
items, rows_, log = run_spec.build_items(lex, "drop", True); em.add_memory_rows(items, lex)
sc = [(it, int(r)) for it, r in zip(items, rows_) if len(it.clue_pos)]
R0 = os.path.join(HERE_, "results", "")
grp_all = pd.read_csv(os.path.join(DATA,"team_split","rows.csv")).set_index("original_index").leakage_group
il = pd.read_csv(R0+"spec_cv5_final/item_ll.csv", index_col=0)
P = pd.read_csv(R0+"spec_team_final/params.csv").set_index("model")
nb, _ = em.make_rich("nb-back+two", lex); nb.p.update({k: float(P.loc["rich:nb-back+two", k]) for k in ["beta","alpha","omega","eps","gb","g2"]})
bp, _ = em.make_rich("back+two", lex); bp.p.update({k: float(P.loc["rich:back+two", k]) for k in ["beta","alpha","omega","eps","gb","g2","kappa"]})
bp0, _ = em.make_rich("back+two", lex); bp0.p.update(bp.p); bp0.p["kappa"] = 0.0
E = lex.E; R=[]; ex=[]
for it, r in sc:
    n, a = len(it.targets), len(it.assassins); c = it.clue_pos[0]
    ta = (E[lex.ids(it.targets)] @ E[lex.ids(it.assassins)].T)
    S = it.S; amax = S[:, n:n+a].max(1); utility(it, 5.6, 0.0); pa = it._ucache[2]
    # similarity to the assassin that is closest to a target (the "dangerous" one)
    j = np.unravel_index(ta.argmax(), ta.shape)[1]; adang = S[:, n+j]
    pnb, pbp, pb0 = np.exp(nb.logp(it)), np.exp(bp.logp(it)), np.exp(bp0.logp(it))
    lq = nb.log_q(it); q = np.exp(lq-logsumexp(lq))
    R.append(dict(row=r, ta=ta.max(), h_amax=amax[c], nb_amax=pnb@amax, bp_amax=pbp@amax, q_amax=q@amax,
                  h_ad=adang[c], nb_ad=pnb@adang, bp_ad=pbp@adang, q_ad=q@adang, h_pa=pa[c], nb_pa=pnb@pa, bp_pa=pbp@pa,
                  rank_ad=pnb@(adang<adang[c]), llr=np.log(pbp[c])-np.log(pnb[c])))
    ex.append((ta.max(), it, c, pnb, pbp, adang, j))
R = pd.DataFrame(R).set_index("row"); R["d_cv"] = il["rich:back+two"]-il["rich:nb-back+two"]; R["d_cv_old"] = il["B-inf"]-il["no-board"]
g = grp_all.reindex(R.index).to_numpy()
def boot(d, gg, B=4000):
    ug = np.unique(gg); gi=[np.where(gg==u)[0] for u in ug]
    bs=[d[np.concatenate([gi[k] for k in rng.integers(0,len(ug),len(ug))])].mean() for _ in range(B)]
    return d.mean(), np.percentile(bs,2.5), np.percentile(bs,97.5)
qs = R.ta.quantile([.25,.5,.75]).to_numpy(); print("target-assassin max similarity quartile cuts", qs.round(3), "max", R.ta.max().round(3))
R["Q"] = np.digitize(R.ta, qs)+1
for lab, m in [("Q1 (assassin far)", R.Q==1), ("Q2", R.Q==2), ("Q3", R.Q==3), ("Q4 (assassin close)", R.Q==4), ("top 10%", R.ta>=R.ta.quantile(.9)), ("ALL", R.Q>0)]:
    s = R[m]; gg = g[m.to_numpy()]
    f = lambda col: "%+.3f [%+.3f,%+.3f]" % boot(s[col].to_numpy() if isinstance(col,str) else col, gg)
    print(f"\n{lab}: n={len(s)}, mean target-assassin sim {s.ta.mean():.3f}")
    print(f"  clue sim to the dangerous assassin: human {s.h_ad.mean():.3f} | memory only {s.q_ad.mean():.3f} | B+ no-board {s.nb_ad.mean():.3f} | B+ full {s.bp_ad.mean():.3f}")
    print("  human - no-board:", f((s.h_ad-s.nb_ad).to_numpy()), "  human - B+ full:", f((s.h_ad-s.bp_ad).to_numpy()), "  B+ full - no-board:", f((s.bp_ad-s.nb_ad).to_numpy()))
    print("  rank of human clue on dangerous-assassin sim among no-board alternatives (0.5 = no avoidance):", "%.3f [%.3f,%.3f]" % boot(s.rank_ad.to_numpy(), gg))
    print("  held-out LL, B+ full minus B+ no-board:", f("d_cv"), "  old memory, B-inf minus no-board:", f("d_cv_old"))
print("\ncorr(target-assassin sim, held-out gain of board) r = %.3f ; with human-minus-noboard assassin sim r = %.3f" % (np.corrcoef(R.ta, R.d_cv)[0,1], np.corrcoef(R.ta, R.h_ad-R.nb_ad)[0,1]))
# does the fitted model penalise assassin-facing clues? examples from the closest cases
ex.sort(key=lambda x: -x[0])
print("\nExamples (closest target-assassin pairs): no-board top clues that point at the assassin, and what the full model does with them")
seen=set()
for ta, it, c, pnb, pbp, adang, j in ex:
    key=(tuple(sorted(it.targets)), it.assassins[j])
    if key in seen: continue
    seen.add(key)
    top = np.argsort(-pnb)[:30]; k = top[np.argmax(adang[top])]
    print(f"  targets {'+'.join(it.targets)} | assassin {it.assassins[j]} (sim {ta:.2f}) | human: {lex.words[it.cand[c]]} (assassin sim {adang[c]:.2f}) | risky clue '{lex.words[it.cand[k]]}' (assassin sim {adang[k]:.2f}): P no-board {pnb[k]:.3f} -> full {pbp[k]:.3f} (x{pbp[k]/pnb[k]:.2f}) | top no-board: {', '.join(lex.words[it.cand[i]] for i in np.argsort(-pnb)[:3])} | top full: {', '.join(lex.words[it.cand[i]] for i in np.argsort(-pbp)[:3])}")
    if len(seen)>=8: break
R.to_csv(os.path.join(HERE_, "results", "assassin_close_cases.csv"))
