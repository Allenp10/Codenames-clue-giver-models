import sys, os; HERE_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE_)  # portable copy of reviews/final_2026-12-14/assassin_checks.py
import numpy as np, pandas as pd
from semantics import Lexicon, DATA
import run_spec, explore_memory as em
from models import utility, literal_listener, logsumexp
rng = np.random.default_rng(0)
lex = em.G["lex"] = Lexicon.load(space="swow", casefold=True)
def boot(d, g, B=4000):
    ug = np.unique(g); gi = [np.where(g==u)[0] for u in ug]
    bs = [d[np.concatenate([gi[j] for j in rng.integers(0,len(ug),len(ug))])].mean() for _ in range(B)]
    return d.mean(), np.percentile(bs,2.5), np.percentile(bs,97.5)
# ---------- A. target selection: are chosen targets farther from the assassins than unchosen greens?
ts = pd.read_csv(os.path.join(DATA,"cultural_codes_target_selection.csv"))
E = lex.E
rows=[]
for r in ts.itertuples():
    g = r.green.split("|"); ch = str(r.chosen).split("|"); a = r.assassins.split("|"); b = r.bystanders.split("|")
    if not all(w in lex.idx for w in g+a+b) or not set(ch)<=set(g): continue
    un = [w for w in g if w not in ch]
    if not un: continue
    S = E[lex.ids(g)] @ E[lex.ids(a)].T; mx = dict(zip(g, S.max(1))); mn = dict(zip(g, S.mean(1)))
    Sb = E[lex.ids(g)] @ E[lex.ids(b)].T; mb = dict(zip(g, Sb.max(1)))
    Sg = E[lex.ids(g)] @ E[lex.ids(g)].T; np.fill_diagonal(Sg, np.nan)
    rows.append(dict(n=len(ch), key=r.assassins, ch_amax=np.mean([mx[w] for w in ch]), un_amax=np.mean([mx[w] for w in un]),
                     ch_bmax=np.mean([mb[w] for w in ch]), un_bmax=np.mean([mb[w] for w in un]),
                     pair=np.nan if len(ch)<2 else np.mean([E[lex.idx[x]]@E[lex.idx[y]] for i,x in enumerate(ch) for y in ch[i+1:]]),
                     allpair=np.nanmean(Sg)))
T = pd.DataFrame(rows); print("A. target selection turns", len(T), "by n", T.n.value_counts().sort_index().to_dict())
for lab, sub in [("all", T), ("n=1", T[T.n==1]), ("n>=2", T[T.n>=2])]:
    g = sub.key.to_numpy()
    print(f"  {lab}: chosen-vs-unchosen closest-assassin sim: chosen {sub.ch_amax.mean():.4f} unchosen {sub.un_amax.mean():.4f} diff %+.4f [%+.4f,%+.4f]" % boot((sub.ch_amax-sub.un_amax).to_numpy(), g))
    print(f"       closest-bystander sim diff %+.4f [%+.4f,%+.4f]" % boot((sub.ch_bmax-sub.un_bmax).to_numpy(), g))
m = T[T.n>=2]; print("  n>=2: similarity between chosen targets %.3f vs average green pair on that board %.3f diff %+.3f [%+.3f,%+.3f]" % (m.pair.mean(), m.allpair.mean(), *boot((m.pair-m.allpair).to_numpy(), m.key.to_numpy())))
# ---------- B, C on the final clue data
items, rows_, log = run_spec.build_items(lex, "drop", True); em.add_memory_rows(items, lex)
sc = [(it, r) for it, r in zip(items, rows_) if len(it.clue_pos)]
grp = pd.read_csv(os.path.join(DATA,"team_split","rows.csv")).set_index("original_index").leakage_group.reindex([r for _, r in sc]).to_numpy()
P = pd.read_csv(os.path.join(HERE_, "results", "spec_team_final", "params.csv")).set_index("model")
nb, _ = em.make_rich("nb-back+two", lex); nb.p.update({k: float(P.loc["rich:nb-back+two", k]) for k in ["beta","alpha","omega","eps","gb","g2"]})
bp, _ = em.make_rich("back+two", lex); bp.p.update({k: float(P.loc["rich:back+two", k]) for k in ["beta","alpha","omega","eps","gb","g2","kappa"]})
R=[]
for it, r in sc:
    n, a = len(it.targets), len(it.assassins); c = it.clue_pos[0]
    S = it.S; Pl = literal_listener(S, 5.6)
    utility(it, 5.6, 0.0); lpw, pa = it._ucache[1], it._ucache[2]
    amax = S[:, n:n+a].max(1); tmin = S[:, :n].min(1); tmax = S[:, :n].max(1); omax = S[:, n+a:].max(1)
    # P(an assassin is among the L0's first n picks) ~ first-pick approx and exact first pick
    pnb = np.exp(nb.logp(it)); pbp = np.exp(bp.logp(it))
    lq = nb.log_q(it); q = np.exp(lq - logsumexp(lq))
    top = np.argsort(-pnb)[:50]
    R.append(dict(h_amax=amax[c], h_tmin=tmin[c], h_tmax=tmax[c], h_omax=omax[c], h_pa=pa[c], h_a_beats_weakest=float(amax[c]>tmin[c]), h_a_is_top_nontarget=float(amax[c]>=omax[c]),
                  h_a_beats_all=float(amax[c]>tmax[c]), h_o_beats_weakest=float(omax[c]>tmin[c]),
                  nb_amax=pnb@amax, nb_pa=pnb@pa, nb_a_beats_weakest=pnb@(amax>tmin), bp_amax=pbp@amax, bp_pa=pbp@pa,
                  sd_pa_nb=np.sqrt(pnb@(pa-pnb@pa)**2), sd_lpw_nb=np.sqrt(pnb@(lpw-pnb@lpw)**2), sd_pa_top=pa[top].std(), sd_lpw_top=lpw[top].std(),
                  rank_pa=(pnb@(pa<pa[c]))))
R = pd.DataFrame(R); print("\nB. human clues, final data n =", len(R)); print(R.mean().round(4).to_string())
for a_, b_ in [("h_amax","nb_amax"),("h_pa","nb_pa"),("h_a_beats_weakest","nb_a_beats_weakest"),("h_amax","bp_amax"),("h_pa","bp_pa")]:
    print(f"  {a_} - {b_}: %+.4f [%+.4f, %+.4f]" % boot((R[a_]-R[b_]).to_numpy(), grp))
print("  share of no-board probability mass on clues with lower assassin mass than the human clue: %.3f (0.5 = no avoidance)" % R.rank_pa.mean(), "[%.3f, %.3f]" % boot(R.rank_pa.to_numpy(), grp)[1:])
k = 1.0
print("C. leverage: beta*SD(logPwin) under no-board dist = %.3f ; kappa=1 * beta * SD(assassin mass) = %.3f" % (float(P.loc['rich:back+two','beta'])*R.sd_lpw_nb.mean(), float(P.loc['rich:back+two','beta'])*R.sd_pa_nb.mean()))
print("   mean assassin L0 mass for human clue %.3f ; chance = 3/board size %.3f" % (R.h_pa.mean(), np.mean([3/len(it.board) for it,_ in sc])))
