"""Faithful re-implementation of the Kumar & Hawkins clue-giver (published baseline).

Kumar, A. A., & Hawkins, R. D. (2025). Lexical search and social reasoning
jointly explain communication in associative reference games. Journal of
Experimental Psychology: General. Code: github.com/hawkrobe/lexical-search-and-pragmatics
(models/search.py, models/pragmatics.py; analysis/experiment1.Rmd).

What their code does, and what we copy (file:function in their repo):

  SEARCH  (search.py: SWOW.run_random_walks, blended.py: save_candidates)
    * Graph: SWOW-EN18 R123 strengths, directed, weighted, restricted to edges
      whose cue AND response are both SWOW cues (12,217 nodes).
    * graph-walker `random_walks(G, n_walks=1000, walk_len=10000, alpha=0.2)`
      from each target word: row-normalised weighted steps, restart to the
      start word with probability 0.2 at every step, a node with no out-edges
      repeats itself. Position 1 of a walk is the target itself.
    * cdf(c, B) = share of ALL walks of the pair (1000 per target, pooled)
      in which c is first visited at a position <= B.
      Budgets B = 2^0 ... 2^13 (= 1 ... 8192).

  PRAGMATICS  (pragmatics.py: create_sim_matrix, literal_guesser)
    * s(c, w) = (cos(c, w) + 1) / 2 on their SWOW embeddings
      (data/exp*/model_input/swow_embeddings.csv; we ship the rows for our
      lexicon in data/kh_swow_embeddings.npz).
    * L0(pair | c) = softmax over ALL word pairs on the board of
      guesser_alpha * s(c, w1) * s(c, w2), guesser_alpha = 50.

  SPEAKER  (pragmatics.py: pragmatic_speaker)
    U(c) = (1 - w) * L0(targets | c) + w * cdf(c, B)       (L0 is a probability)
    P(c) ∝ exp(alpha * U(c))
    Grid (make_param_grid.py): alpha in {1,2,4,6,8,10,12,14,16,20,24,28,32},
    w in {0, .01, ..., 1} (19 values), B in 2^0..2^13. They pick the grid
    point with the highest summed log-likelihood (per difficulty level).

Deliberate differences, needed to compare against our models on the same footing
:
  1. Response space. Their public function normalises over the clues humans gave
     for that pair (`clueset`), but their published numbers are normalised over
     their full vocabulary (see kh_repro_2026-12-15/). Here the speaker is
     normalised over our shared vocabulary V(x) (legal_candidates: the legal
     clues for the board), like models A and B.
  2. 3-target turns. K&H define pairs only. The natural extension:
     L0 over all k-word subsets of the board with product
     semantics, and cdf pooled over the walks from all k targets.
  3. Board roles are ignored, exactly as in K&H (assassins are just other words).
  4. Optional lapse ell (shared with A and B): P~ = (1-ell) P + ell/|V(x)|.
  5. Walk length 8192 instead of 10000 (budgets never look past 8192).
  6. Our SWOW-EN18 file differs from their swow_strengths.csv in ~0.1% of
     edges (1,378 of 1,066,426, e.g. capitalised cues such as 'Baptist').
"""
from __future__ import annotations

import csv
import itertools
import os
import zlib

import numpy as np

from semantics import DATA, find_swow

BUDGETS = 2 ** np.arange(14)                         # 1 ... 8192
ALPHA_GRID = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32]
W_GRID = [0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.16, 0.20, 0.32, 0.36, 0.40,
          0.5, 0.6, 0.64, 0.7, 0.8, 0.9, 1]
GUESSER_ALPHA = 50.0
CACHE = os.path.join(DATA, "kh_cache")


# ============================================================ lexical search
class SwowWalker:
    """Weighted random walks with restart on the SWOW cue graph (graph-walker
    semantics), vectorised over walks."""

    def __init__(self, path=None):
        import pandas as pd
        from scipy import sparse
        path = path or find_swow("R123")
        if path is None:
            raise FileNotFoundError("needs strength.SWOW-EN.R123*.csv (see README)")
        df = pd.read_csv(path, sep="\t", keep_default_na=False, quoting=csv.QUOTE_NONE)
        scol = [c for c in df.columns if c.lower().endswith("strength")][0]
        cues = sorted(set(df.cue))
        self.words = cues
        self.idx = {w: i for i, w in enumerate(cues)}
        df = df[df.response.isin(self.idx)]
        r = df.cue.map(self.idx).to_numpy(); c = df.response.map(self.idx).to_numpy()
        n = len(cues)
        A = sparse.csr_matrix((df[scol].to_numpy(np.float64), (r, c)), shape=(n, n))
        A.sum_duplicates()
        rs = np.asarray(A.sum(axis=1)).ravel()
        self.deg = np.diff(A.indptr)
        # global monotone cumulative weights: row r occupies (r, r+1]
        cum = np.zeros(A.nnz)
        for i in range(n):
            a, b = A.indptr[i], A.indptr[i + 1]
            if b > a:
                cs = np.cumsum(A.data[a:b]) / rs[i]
                cs[-1] = 1.0
                cum[a:b] = i + cs
        self.gcum, self.indices = cum, A.indices.astype(np.int64)
        self.n = n
        print(f"[kh] SWOW walk graph: {n} nodes, {A.nnz} edges")

    def first_visit_counts(self, word, n_walks=1000, walk_len=8192, restart=0.2, seed=0):
        """(len(BUDGETS), n) array: number of walks whose first visit to each
        node is at position <= B (position 1 = the start word)."""
        rng = np.random.default_rng(seed)
        s = self.idx[word]
        cur = np.full(n_walks, s, dtype=np.int64)
        fv = np.zeros((n_walks, self.n), dtype=np.int16)
        ar = np.arange(n_walks)
        fv[ar, cur] = 1
        for k in range(2, walk_len + 1):
            dead = self.deg[cur] == 0
            u = 1.0 - rng.random(n_walks)                       # (0, 1]
            j = np.searchsorted(self.gcum, cur + u, side="left")
            nxt = self.indices[np.minimum(j, len(self.indices) - 1)]
            nxt = np.where(rng.random(n_walks) < restart, s, nxt)
            nxt = np.where(dead, cur, nxt)
            cur = nxt
            new = fv[ar, cur] == 0
            fv[ar[new], cur[new]] = k
        out = np.zeros((len(BUDGETS), self.n), dtype=np.uint16)
        for b, B in enumerate(BUDGETS):
            out[b] = ((fv > 0) & (fv <= B)).sum(axis=0)
        return out


def walk_counts(words, n_walks=1000, walk_len=8192, seed=1235, walker=None):
    """Per-target first-visit counts, cached on disk in data/kh_cache/."""
    os.makedirs(CACHE, exist_ok=True)
    gi = os.path.join(CACHE, ".gitignore")
    if not os.path.exists(gi):
        open(gi, "w").write("*\n")
    out, todo = {}, []
    for w in words:
        f = os.path.join(CACHE, f"walks_{n_walks}_{walk_len}_{seed}_{w}.npy")
        if os.path.exists(f):
            out[w] = np.load(f)
        else:
            todo.append((w, f))
    if todo:
        walker = walker or SwowWalker()
        for i, (w, f) in enumerate(todo):
            node = w if w in walker.idx else w.capitalize()     # 'march' is the SWOW cue 'March'
            if node not in walker.idx:
                continue
            c = walker.first_visit_counts(node, n_walks, walk_len, seed=seed + zlib.crc32(w.encode()) % 10_000)
            np.save(f, c); out[w] = c
            if (i + 1) % 10 == 0:
                print(f"[kh] walks {i + 1}/{len(todo)}", flush=True)
    return out


def walk_vocab():
    """SWOW cue list in walk order (same rule as SwowWalker, without walking)."""
    import pandas as pd
    df = pd.read_csv(find_swow("R123"), sep="\t", keep_default_na=False,
                     quoting=csv.QUOTE_NONE, usecols=["cue"])
    return sorted(set(df.cue))


# ================================================================ pragmatics
class KHEmbeddings:
    def __init__(self, path=os.path.join(DATA, "kh_swow_embeddings.npz")):
        z = np.load(path, allow_pickle=False)
        self.words = z["words"].tolist()
        self.idx = {w: i for i, w in enumerate(self.words)}
        E = z["E"].astype(np.float64)
        self.E = E / np.linalg.norm(E, axis=1, keepdims=True)

    def sim01(self, a_words, b_words):
        """(cos + 1)/2, zero rows for words without an embedding."""
        A = np.zeros((len(a_words), self.E.shape[1])); B = np.zeros((len(b_words), self.E.shape[1]))
        for i, w in enumerate(a_words):
            if w in self.idx: A[i] = self.E[self.idx[w]]
        for i, w in enumerate(b_words):
            if w in self.idx: B[i] = self.E[self.idx[w]]
        return (A @ B.T + 1.0) / 2.0


def literal_guesser_targets(S01, n_targets, guesser_alpha=GUESSER_ALPHA):
    """L0(target set | c) for every candidate c: softmax over all k-subsets of
    the board of guesser_alpha * prod_{w in subset} s(c, w).
    S01: (C, |board|) with the k targets in the first k columns."""
    C, nb = S01.shape
    combos = list(itertools.combinations(range(nb), n_targets))
    tgt = combos.index(tuple(range(n_targets)))
    logits = np.empty((C, len(combos)))
    for j, cmb in enumerate(combos):
        logits[:, j] = guesser_alpha * np.prod(S01[:, cmb], axis=1)
    m = logits.max(axis=1, keepdims=True)
    lz = m[:, 0] + np.log(np.exp(logits - m).sum(axis=1))
    return np.exp(logits[:, tgt] - lz)


# =================================================================== speaker
class KHSpeaker:
    """Kumar & Hawkins speaker on our Items.

    log P(c) = alpha * U_B(c) - log sum_{c' in V(x)} exp(alpha * U_B(c'))
    U_B(c)   = (1 - w) * L0(targets | c) + w * cdf(c, B)
    optional lapse: (1 - ell) P + ell / |V(x)|
    """
    name = "K&H"

    def __init__(self, lex, alpha=12.0, w=0.32, budget=256, lapse=0.0):
        self.lex = lex
        self.p = dict(alpha=alpha, w=w, budget=budget, lapse=lapse)

    @staticmethod
    def prepare(items, lex, emb: KHEmbeddings, counts, walk_words):
        """Attach item.kh_L0 (C,) and item.kh_cdf (len(BUDGETS), C)."""
        widx = {w: i for i, w in enumerate(walk_words)}
        for it in items:
            if getattr(it, "kh_L0", None) is not None:
                continue
            cw = [lex.words[i] for i in it.cand]
            S01 = emb.sim01(cw, it.board)
            it.kh_L0 = literal_guesser_targets(S01, len(it.targets))
            cpos = np.array([widx.get(w, widx.get(w.capitalize(), -1)) for w in cw])
            ok = cpos >= 0
            cdf = np.zeros((len(BUDGETS), len(cw)))
            nw = 0
            for t in it.targets:
                if t in counts:
                    cdf[:, ok] += counts[t][:, cpos[ok]]
                    nw += 1000
            it.kh_cdf = cdf / max(nw, 1)
        return items

    def logp(self, it):
        p = self.p
        b = int(np.searchsorted(BUDGETS, p["budget"]))
        U = (1 - p["w"]) * it.kh_L0 + p["w"] * it.kh_cdf[b]
        s = p["alpha"] * U
        lp = s - (s.max() + np.log(np.exp(s - s.max()).sum()))
        if p["lapse"] > 0:
            lp = np.logaddexp(np.log1p(-p["lapse"]) + lp, np.log(p["lapse"] / len(lp)))
        return lp


def item_ll(model, items):
    """Per-item summed log-lik of the human clues (0-length items skipped)."""
    return np.array([float(np.dot(it.clue_w, model.logp(it)[it.clue_pos]))
                     for it in items if len(it.clue_pos)])


def fit_grid(model, items, lapses=(0.0,), alphas=ALPHA_GRID, ws=W_GRID, budgets=BUDGETS):
    """Faithful K&H fitting: exhaustive grid, highest summed log-likelihood.
    Vectorised: precompute per-item arrays once."""
    best = (-np.inf, None)
    its = [it for it in items if len(it.clue_pos)]
    for b in budgets:
        bi = int(np.searchsorted(BUDGETS, b))
        for w in ws:
            Us = [(1 - w) * it.kh_L0 + w * it.kh_cdf[bi] for it in its]
            for a in alphas:
                for ell in lapses:
                    ll = 0.0
                    for it, U in zip(its, Us):
                        s = a * U
                        lp = s - (s.max() + np.log(np.exp(s - s.max()).sum()))
                        if ell > 0:
                            lp = np.logaddexp(np.log1p(-ell) + lp, np.log(ell / len(lp)))
                        ll += float(np.dot(it.clue_w, lp[it.clue_pos]))
                    if ll > best[0]:
                        best = (ll, dict(alpha=a, w=w, budget=int(b), lapse=ell))
    model.p.update(best[1])
    return -best[0]


def fit_continuous(model, items, budgets=BUDGETS, fit_lapse=True):
    """Refinement (not in K&H): alpha, w (and lapse) by Nelder-Mead at each
    budget; keep the best budget."""
    from scipy.optimize import minimize
    its = [it for it in items if len(it.clue_pos)]
    best = (np.inf, None)
    for b in budgets:
        bi = int(np.searchsorted(BUDGETS, b))

        def nll(x):
            a = np.exp(x[0]); w = 1 / (1 + np.exp(-x[1]))
            ell = 1 / (1 + np.exp(-x[2])) if fit_lapse else 0.0
            tot = 0.0
            for it in its:
                s = a * ((1 - w) * it.kh_L0 + w * it.kh_cdf[bi])
                lp = s - (s.max() + np.log(np.exp(s - s.max()).sum()))
                if ell > 0:
                    lp = np.logaddexp(np.log1p(-ell) + lp, np.log(ell / len(lp)))
                tot -= float(np.dot(it.clue_w, lp[it.clue_pos]))
            return tot

        x0 = np.array([np.log(12.0), 0.0, -4.0])
        r = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=300, xatol=1e-3, fatol=1e-3))
        if r.fun < best[0]:
            a = float(np.exp(r.x[0])); w = float(1 / (1 + np.exp(-r.x[1])))
            ell = float(1 / (1 + np.exp(-r.x[2]))) if fit_lapse else 0.0
            best = (r.fun, dict(alpha=a, w=w, budget=int(b), lapse=ell))
    model.p.update(best[1])
    return best[0]
