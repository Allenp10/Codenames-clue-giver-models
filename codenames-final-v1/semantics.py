"""Semantic representations shared by both speaker models.

Three ingredients:
  * a SIMILARITY space s(c, w) used for the guesser and the clue utility.
      'vec'  : 300-d spaCy en_core_web_lg vectors (distributional)
      'swow' : 300-d vectors from SWOW associations (PPMI + SVD, as in
               Kumar et al. 2021), i.e. an associative space
  * an associative RETRIEVAL matrix W[t, c] = P(response c | cue t) from the
    Small World of Words norms (SWOW-EN18, R123 or R1 strengths). This is
    what Model B samples candidate clues from.
  * a lexical prior f(c) = z-scored SUBTLEX log frequency.

SWOW is looked for in ./data/ and in ../../SWOW-EN18/ (the project folder),
or wherever the SWOW_DIR environment variable points. Without it everything
still runs with vector-based retrieval.
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SWOW_DIRS = [os.environ.get("SWOW_DIR", ""), DATA,
             os.path.join(HERE, "..", "..", "SWOW-EN18")]

STOPWORDS = frozenset("""a about above across after again against all along already also although always am among an and any anyone anything are around as at be because been before behind being below between beyond both but by can cannot could did do does doing down during each either else ever every everybody everyone everything few for from further get gonna got had has have having he hello her here hers herself hey him himself his how however i if in into is it its itself just later let lets may me might more most must my myself near neither never no nobody nor not nothing now of off often oh ok okay on once only onto or other ought our ours ourselves out over own per same shall she should since so some someone something sometimes soon still such than that the their theirs them themselves then there these they this those though through to too toward towards uh um under unless until up upon very via wanna was we were what whatever when whenever where wherever whether which while who whoever whom why will with within without would yeah yes yet you your yours yourself yourselves""".split())


def find_swow(kind="R123"):
    for d in SWOW_DIRS:
        if d and os.path.isdir(d):
            hits = sorted(glob.glob(os.path.join(d, f"strength.SWOW-EN.{kind}*.csv")))
            if hits:
                return hits[0]
    return None


class Lexicon:
    """Word list + vectors + log word frequency (+ optional SWOW)."""

    def __init__(self, words, E, logfreq, is_candidate):
        self.words = list(words)
        self.idx = {w: i for i, w in enumerate(self.words)}
        self.E_vec = np.asarray(E, dtype=np.float32)
        self.E = self.E_vec                                  # active similarity space
        self.space = "vec"
        lf = np.asarray(logfreq, dtype=np.float32)
        lf = np.where(np.isnan(lf), np.nanmin(lf), lf)       # missing -> lowest
        self.logfreq = (lf - lf.mean()) / lf.std()           # z-scored
        # function words are never sensible clues: drop them from the candidates
        self.is_candidate = np.asarray(is_candidate, dtype=bool) & \
            np.array([w not in STOPWORDS for w in self.words])
        self.cand = np.where(self.is_candidate)[0]
        self.W = None          # scipy.sparse CSR, W[t, c] = P(c | t) from SWOW
        self.E_swow = None

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path=None, swow="auto", kind="R123", space="vec", casefold=False):
        path = path or os.path.join(DATA, "lexicon_lg.npz")
        z = np.load(path, allow_pickle=False)
        lex = cls(z["words"].tolist(), z["E"], z["logfreq"], z["is_candidate"])
        f = find_swow(kind) if swow == "auto" else swow
        if f:
            lex.load_swow(f, casefold=casefold)
        lex.set_space(space)
        return lex

    def load_swow(self, path, casefold=False):
        """Read SWOW strengths (tab-separated: cue, response, R*, N, R*.Strength).
        casefold=True: a SWOW word that is not in the (lower-case) lexicon but whose
        lower-case form is, is mapped to that form (cue 'March' -> board word 'march';
        capitalised responses are pooled with their lower-case twin). A cue is only
        folded when its lower-case form is not itself a SWOW cue."""
        import pandas as pd
        from scipy import sparse
        df = pd.read_csv(path, sep="\t", keep_default_na=False, quoting=csv.QUOTE_NONE)
        scol = [c for c in df.columns if c.lower().endswith("strength")][0]
        self.casefold = bool(casefold)
        if casefold:
            cues = set(df.cue)
            lc, lr = df.cue.str.lower(), df.response.str.lower()
            mc = ~df.cue.isin(self.idx) & lc.isin(self.idx) & ~lc.isin(cues)
            mr = ~df.response.isin(self.idx) & lr.isin(self.idx)
            self.folded_cues = sorted(set(df.cue[mc]))
            df = df.assign(cue=df.cue.where(~mc, lc), response=df.response.where(~mr, lr))
            df = df.groupby(["cue", "response"], as_index=False, sort=False)[scol].sum()
            print(f"[semantics] case-folded cues {self.folded_cues}; {int(mr.sum())} response rows folded")
        df = df[df.cue.isin(self.idx) & df.response.isin(self.idx)]
        r = df.cue.map(self.idx).to_numpy(); c = df.response.map(self.idx).to_numpy()
        n = len(self.words)
        self.W = sparse.csr_matrix((df[scol].to_numpy(np.float64), (r, c)), shape=(n, n))
        self.swow_file = os.path.basename(path)
        print(f"[semantics] SWOW {self.swow_file}: {len(set(r))} cues, {len(df)} cue-response pairs")

    def swow_vectors(self, dim=300):
        """Associative space: PPMI of the symmetrised SWOW graph, then SVD
        (cached in data/). Words with no SWOW edges get a zero vector."""
        if self.E_swow is not None:
            return self.E_swow
        cache = os.path.join(DATA, f"swow_vectors_{self.swow_file.split('.')[2]}{'cf' if getattr(self, 'casefold', False) else ''}_{len(self.words)}.npy")
        if os.path.exists(cache):
            self.E_swow = np.load(cache)
            return self.E_swow
        from scipy.sparse.linalg import svds
        A = (self.W + self.W.T).tocoo()
        tot = A.sum(); rs = np.asarray(A.sum(axis=1)).ravel()
        pmi = np.log(A.data * tot / (rs[A.row] * rs[A.col]))
        keep = pmi > 0
        from scipy import sparse
        P = sparse.csr_matrix((pmi[keep], (A.row[keep], A.col[keep])), shape=A.shape)
        U, S, _ = svds(P, k=dim)
        E = (U * np.sqrt(S)).astype(np.float32)
        nrm = np.linalg.norm(E, axis=1, keepdims=True)
        E = np.where(nrm > 0, E / np.maximum(nrm, 1e-12), 0)
        np.save(cache, E)
        self.E_swow = E
        return E

    def set_space(self, space):
        if space == "swow":
            if self.W is None:
                raise ValueError("space='swow' needs the SWOW strength file")
            self.E = self.swow_vectors()
        else:
            self.E = self.E_vec
        self.space = space
        return self

    # ---------------------------------------------------------- similarity
    def ids(self, words):
        return np.array([self.idx[w] for w in words], dtype=int)

    def has(self, w):
        return w in self.idx

    def has_vector(self, w):
        """In the SWOW space a few words have no associations (zero vector)."""
        return w in self.idx and bool(np.any(self.E[self.idx[w]]))

    def sim(self, a_ids, b_ids, E=None):
        """Cosine similarity matrix between two index arrays."""
        E = self.E if E is None else E
        return E[a_ids] @ E[b_ids].T

    def swow_rows(self, target_ids, cand_ids):
        """Dense (T, C) block of SWOW strengths, or None."""
        if self.W is None:
            return None
        return np.asarray(self.W[target_ids][:, cand_ids].todense())


def legal_candidates(lex: Lexicon, board_words):
    """Candidate clues: lexicon words that are not on the board and do not
    share a stem (crude substring rule) with a board word."""
    board = [w.lower() for w in board_words]
    keep = []
    for i in lex.cand:
        w = lex.words[i]
        bad = False
        for b in board:
            if w == b or (len(b) >= 4 and len(w) >= 4 and (w.startswith(b) or b.startswith(w))):
                bad = True
                break
        if not bad:
            keep.append(i)
    return np.array(keep, dtype=int)
