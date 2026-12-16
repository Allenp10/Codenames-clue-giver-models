"""Shared setup for the Wilson & Collins (2019) checks on the team-spec data
(run_spec.py: CC 2-3 targets, turns with a non-SWOW board word dropped,
official grouped team split). Parameters come from results/spec_team/params.csv
(fitted on the team TRAIN rows)."""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd

import baselines_kh as kh
from models import utility, logsumexp, fit
from run_spec import build_items, splits
from run_team_split import make
from semantics import Lexicon

# WC_MEMORY=vec   (default) original word-vector fallback, results/spec_team -> results/wc_checks
# WC_MEMORY=swow  all-SWOW memory, results/spec_team_swowmem
# WC_MEMORY=final all-SWOW memory + case-folded SWOW ('March' -> 'march', 787 turns): results/spec_team_final
MEM = os.environ.get("WC_MEMORY", "vec")
SUF = {"vec": "", "swow": "_swowmem", "final": "_final"}[MEM]
OUT = os.path.join(HERE, "results", "wc_checks" + SUF)
os.makedirs(OUT, exist_ok=True)
SPEC = os.path.join(HERE, "results", "spec_team" + SUF)
CASEFOLD = MEM == "final"
if MEM != "vec":
    from models import SamplingSpeaker
    SamplingSpeaker.fallback = "swow"
FIT_NAMES = ["B-inf", "B-16", "no-board", "B-1", "A", "K&H"]


def load():
    lex = Lexicon.load(space="swow", casefold=CASEFOLD)
    items, rows, log = build_items(lex, "drop", full_board=CASEFOLD)
    if CASEFOLD:                                   # final configuration: richer-memory model needs these rows
        import explore_memory as em
        em.G["lex"] = lex; em.add_memory_rows(items, lex)
    targets = sorted(set(w for it in items for w in it.targets))
    emb = kh.KHEmbeddings()
    if CASEFOLD:                                   # final: K&H with the shared SWOW embedding ("K&H-shared" fit)
        class emb:
            @staticmethod
            def sim01(x, y):
                return (lex.sim(lex.ids(x), lex.ids(y)).astype(np.float64) + 1.0) / 2.0
    kh.KHSpeaker.prepare(items, lex, emb, kh.walk_counts(targets), kh.walk_vocab())
    test = splits(rows, "team")[0]
    return lex, items, rows, test


class Uniform:
    p = {}
    def logp(self, it):
        return np.full(len(it.cand), -np.log(len(it.cand)))


def params():
    P = pd.read_csv(os.path.join(SPEC, "params.csv"))
    out = {}
    for r in P.itertuples():
        d = {k: v for k, v in r._asdict().items() if k not in ("Index", "model", "fold", "train_nll", "nll_first", "nit", "nfev", "converged") and v == v}
        out[r.model] = d
    if "K&H-shared" in out:
        out["K&H"] = out["K&H-shared"]
    return out


def model_at(name, lex, p):
    if name == "uniform":
        return Uniform()
    if name == "K&H":
        m = kh.KHSpeaker(lex)
        m.p.update({k: p[k] for k in ("alpha", "w", "budget", "lapse") if k in p}); m.p["budget"] = int(m.p["budget"])
        return m
    if name.startswith("rich:"):
        import explore_memory as em
        m, _ = em.make_rich(name[5:], lex)
    else:
        m, _ = make(name, lex)
    m.p.update({k: float(v) for k, v in p.items() if k in m.p})
    return m


def free_params(name, lex):
    return make(name, lex)[1]
