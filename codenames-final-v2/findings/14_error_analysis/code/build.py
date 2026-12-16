import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import pickle, csv
import numpy as np, pandas as pd
from nltk.corpus import wordnet as wn
from semantics import Lexicon, find_swow
import run_spec, explore_memory as em
lex = em.G["lex"] = Lexicon.load(space="swow", casefold=True)
items, rows, log = run_spec.build_items(lex, "drop", True); em.add_memory_rows(items, lex)
tests = run_spec.splits(rows, "cv5")
J = os.path.join(ROOT, "results", "spec_cv5_final", "jobs") + os.sep
# SWOW raw vocabulary incl. phrases
sw = pd.read_csv(find_swow("R123"), sep="\t", keep_default_na=False, quoting=csv.QUOTE_NONE)
phr = set(sw.cue.str.lower()) | set(sw.response.str.lower())
def compound(c, t):
    for a, b in ((c, t), (t, c)):
        for j in ("", " ", "-"):
            s = a + j + b
            if s in phr or wn.synsets(a + "_" + b) or (j == "" and wn.synsets(s)): return f"{a} {b}"
    return ""
def hyper_closure(w):
    out = set()
    for s in wn.synsets(w, "n"):
        for p in s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()):
            if p.min_depth() >= 4: out |= {l.lower() for l in p.lemma_names()}
    return out
HC = {}
def is_hyper(c, t):   # clue names a category the target belongs to
    if t not in HC: HC[t] = hyper_closure(t)
    return c in HC[t]
def is_hypo(c, t):    # clue is a kind/instance of the target
    if c not in HC: HC[c] = hyper_closure(c)
    return t in HC[c]
out = []
for f, te in enumerate(tests):
    p = pickle.load(open(J + f"rich:back+two_{f}.pkl", "rb"))
    m, _ = em.make_rich("back+two", lex); m.p.update({k: float(v) for k, v in p[2].items() if k in m.p})
    pA = pickle.load(open(J + f"A_{f}.pkl", "rb"))
    for i in np.where(te)[0]:
        it = items[i]; T = it.targets; n = len(T); clue = next(iter(it.clues))
        d = dict(row=int(rows[i]), fold=f, n=n, targets="+".join(T), clue=clue, scorable=len(it.clue_pos) > 0)
        if d["scorable"]:
            c = it.clue_pos[0]; lp = m.logp(it)
            words = [lex.words[k] for k in it.cand]; top = np.argsort(-lp)[:3]
            F = it.Wq[:, c] > 0; B = it.Wb[:, c] > 0; T2 = it.W2[:, c] > 0
            s = it.S[c, :n]
            d.update(ll=float(lp[c]), rank=int((lp > lp[c]).sum()) + 1, model_top="|".join(words[k] for k in top), p_top=float(np.exp(lp[top[0]])),
                     n_fwd=int(F.sum()), n_back=int(B.sum()), n_dir=int((F | B).sum()), n_two=int((F | B | T2).sum()),
                     sim_max=float(s.max()), sim_min=float(s.min()), freq=float(lex.logfreq[it.cand[c]]),
                     n_hyper=sum(is_hyper(clue, t) for t in T), n_hypo=sum(is_hypo(clue, t) for t in T),
                     compounds="|".join(x for x in (compound(clue, t) for t in T) if x))
            d["n_comp"] = len([x for x in d["compounds"].split("|") if x])
        out.append(d)
D = pd.DataFrame(out); D.to_csv("clues.csv", index=False)
il = pd.read_csv(os.path.join(ROOT, "results", "spec_cv5_final", "item_ll.csv"), index_col=0)
S = D[D.scorable].set_index("row")
print("check vs item_ll: max diff", float((S.ll - il["rich:back+two"].reindex(S.index)).abs().max()), len(S))
