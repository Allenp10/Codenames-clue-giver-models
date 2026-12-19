"""Model C: MCMC (chain-based local search) clue-giver.

EXPLORATORY add-on. It reuses models.py / semantics.py unchanged.

Same goal as Models A and B (the utility U(c) from models.utility), and the
same associative memory (q(c | T) from SamplingSpeaker.log_q). What changes is
HOW candidates are generated:

  B (SamplingSpeaker): K independent draws c_1..c_K ~ q(. | T), then pick one
                       with prob ∝ exp(β U(c_k)).
  C (MCMCSpeaker):     a Metropolis-Hastings chain. Start x_1 ~ q(. | T)
                       (= one retrieval from the targets), then for k = 2..K
                         with prob ρ   : LOCAL move, propose a SWOW associate
                                         of the current word, c' ~ G(x_k -> .)
                         with prob 1-ρ : RESTART move, propose a fresh
                                         retrieval c' ~ q(. | T)
                       accept with the MH probability for the target
                         π(c) ∝ q(c | T) exp(β U(c)),
                       and say x_K (the word the chain sits on after K
                       candidates have been considered).

So both models consider K candidate words, and both converge to the SAME
K = ∞ limit (π is exactly B's K = ∞ distribution). They differ only in the
finite-K dynamics: independent vs. sequential/local search. ρ measures how
local the search is (ρ = 0: global but sequential, ρ = 1: pure random walk
on the association network).

Local proposal. G(c -> c') = A(c,c') / d(c) with A = W + Wᵀ the symmetrised
SWOW strength graph (an association in either direction counts), d(c) its
weighted degree. Because A is symmetric the Hastings correction is just
d(c) / d(c'):
    a_local(c -> c') = min(1, π(c') d(c) / (π(c) d(c'))).
Restart proposal (independence sampler with proposal q):
    a_restart(c -> c') = min(1, w(c') / w(c)),  w = exp(β U).
Each kernel satisfies detailed balance for π, so any mixture does too.

Likelihood. No closed form, but no simulation needed either: the chain lives
on a finite state space (the lexicon), so we push the whole distribution
forward, p_{k+1} = p_k T, with a sparse matrix-vector product per step
(local kernel) and an O(C log C) sorted-cumsum trick (restart kernel).
P_K(c) = p_K(c) is therefore EXACT, and one pass gives every K at once.

hastings=False gives a "naive" local search that accepts with
min(1, w(c')/w(c)) for both kernels (ignores the proposal asymmetry). Its
K = ∞ limit is no longer π (it is biased toward well-connected words).
"""
from __future__ import annotations

import numpy as np

from models import SamplingSpeaker, utility, logsumexp


class AssocGraph:
    """Symmetrised SWOW graph over the whole lexicon (built once)."""

    def __init__(self, lex, top_k=None):
        from scipy import sparse
        W = lex.W.tocsr().astype(np.float64)
        if top_k:                                   # keep each cue's top_k responses
            rows, cols, vals = [], [], []
            for i in range(W.shape[0]):
                s, e = W.indptr[i], W.indptr[i + 1]
                if e > s:
                    o = np.argsort(-W.data[s:e])[:top_k]
                    rows.append(np.full(len(o), i)); cols.append(W.indices[s:e][o]); vals.append(W.data[s:e][o])
            W = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=W.shape)
        A = (W + W.T).tocsr()
        A.setdiag(0); A.eliminate_zeros(); A.sort_indices()
        self.A = A
        self.n = A.shape[0]
        self.d = np.asarray(A.sum(axis=1)).ravel()
        self.logd = np.log(np.where(self.d > 0, self.d, 1.0))
        self.row = np.repeat(np.arange(self.n), np.diff(A.indptr))
        self.col = A.indices
        self.G = A.data / np.where(self.d > 0, self.d, 1.0)[self.row]   # proposal probs
        self.AT_struct = None

    def hops_from(self, sources):
        """Unweighted shortest-path hop counts from each source (rows)."""
        from scipy.sparse.csgraph import shortest_path
        return shortest_path(self.A, unweighted=True, directed=False, indices=np.asarray(sources))


class MCMCSpeaker:
    name = "C: MCMC"

    def __init__(self, lex, graph: AssocGraph, K=8, rho=0.9, hastings=True,
                 base: SamplingSpeaker | None = None, **params):
        """`base` supplies q(c|T) and the utility parameters (lam, beta, alpha,
        omega, kappa, eps). Any **params override base.p."""
        self.lex, self.g, self.K, self.rho, self.hastings = lex, graph, K, rho, hastings
        self.base = base or SamplingSpeaker(lex, K=np.inf, seed_mode="both", retrieval="swow")
        self.base.p.update(params)
        self.p = self.base.p

    # ------------------------------------------------------------ pieces
    def _pieces(self, item):
        p = self.p
        C = item.cand
        logq_c = self.base.log_q(item)
        logq_c = logq_c - logsumexp(logq_c)
        bu_c = p["beta"] * utility(item, p["lam"], p["kappa"], self.base.listener)
        n = self.g.n
        q = np.zeros(n); q[C] = np.exp(logq_c)
        lpi = np.full(n, -np.inf)
        lpi[C] = logq_c + bu_c if self.hastings else bu_c
        lw = np.full(n, -np.inf); lw[C] = bu_c - bu_c.max()
        return C, q, lpi, lw

    def _local_kernel(self, lpi, lw):
        """Sparse matrix M[c, c'] = G(c->c') a(c->c') and the stay mass."""
        from scipy import sparse
        g = self.g
        if self.hastings:
            la = lpi[g.col] - lpi[g.row] + g.logd[g.row] - g.logd[g.col]
        else:
            la = lw[g.col] - lw[g.row]
        with np.errstate(invalid="ignore"):
            a = np.exp(np.minimum(0.0, la))
        a[~np.isfinite(lpi[g.col])] = 0.0           # illegal destination: reject
        a[~np.isfinite(a)] = 0.0                    # illegal source (never occupied)
        data = g.G * a
        M = sparse.csr_matrix((data, g.col, g.A.indptr), shape=(g.n, g.n))
        stay = 1.0 - np.asarray(M.sum(axis=1)).ravel()
        return M.T.tocsr(), stay

    @staticmethod
    def _restart_prep(C, q, lw):
        """Precompute the independence-sampler (restart) kernel on cand set C."""
        w = np.exp(np.maximum(lw[C], -300.0))
        o = np.argsort(w)                              # ascending
        ws, qs = w[o], q[C][o]
        # stay(c) = 1 - [ Σ_{w'>=w} q' + (1/w) Σ_{w'<w} q' w' ]
        cq_ge = np.cumsum(qs[::-1])[::-1]              # Σ_{j>=i} q_j
        cqw_lt = np.concatenate([[0.0], np.cumsum(qs * ws)[:-1]])
        stay_s = 1.0 - (cq_ge + cqw_lt / ws)
        stay = np.empty_like(w); stay[o] = np.clip(stay_s, 0.0, 1.0)
        return o, ws, qs, stay

    @staticmethod
    def _restart_step(pC, prep):
        o, ws, qs, stay = prep
        ps = pC[o]
        cp_le = np.cumsum(ps)                          # Σ_{w<=w'} p
        pw = ps / ws
        tail = np.concatenate([np.cumsum(pw[::-1])[::-1][1:], [0.0]])   # Σ_{w>w'} p/w
        inflow_s = qs * (cp_le + ws * tail)
        inflow = np.empty_like(pC); inflow[o] = inflow_s
        return inflow + stay * pC

    # ------------------------------------------------------------ forward
    def forward(self, item, Ks, absorb=None):
        """Distributions p_K over the item's candidates (cand order) for every
        K in Ks (K = number of candidates considered, K=1 -> q).
        absorb: optional boolean mask over cand; if given, returns instead the
        survival curve P(chain has not entered the mask by step k), k=1..max(Ks)."""
        C, q, lpi, lw = self._pieces(item)
        rho = self.rho
        Mt, stay1 = self._local_kernel(lpi, lw) if rho > 0 else (None, None)
        prep = self._restart_prep(C, q, lw) if rho < 1 else None
        p = q.copy()
        out, surv = {}, []
        Kmax = int(max(Ks))
        if absorb is not None:
            hit = np.zeros(self.g.n, bool); hit[C[absorb]] = True
            p[hit] = 0.0
        for k in range(1, Kmax + 1):
            if k in Ks:
                out[k] = p[C].copy()
            if absorb is not None:
                surv.append(p.sum())
            if k == Kmax:
                break
            nxt = np.zeros_like(p)
            if rho > 0:
                nxt += rho * (Mt @ p + stay1 * p)
            if rho < 1:
                r = np.zeros_like(p)
                r[C] = self._restart_step(p[C], prep)
                nxt += (1 - rho) * r
            p = nxt
            if absorb is not None:
                p[hit] = 0.0
        return np.array(surv) if absorb is not None else out

    def forward_multi(self, item, Ks, rhos):
        """Like forward() for several ρ at once (kernels built once).
        Returns {rho: {K: p_K over cand}}."""
        C, q, lpi, lw = self._pieces(item)
        Mt, stay1 = self._local_kernel(lpi, lw)
        prep = self._restart_prep(C, q, lw)
        Kmax = int(max(Ks))
        res = {}
        for rho in rhos:
            p = q.copy(); out = {}
            for k in range(1, Kmax + 1):
                if k in Ks:
                    out[k] = p[C].copy()
                if k == Kmax:
                    break
                nxt = np.zeros_like(p)
                if rho > 0:
                    nxt += rho * (Mt @ p + stay1 * p)
                if rho < 1:
                    r = np.zeros_like(p); r[C] = self._restart_step(p[C], prep)
                    nxt += (1 - rho) * r
                p = nxt
            res[rho] = out
        return res

    def logp(self, item):
        if not np.isfinite(self.K):
            return self.base.__class__.logp(self._as_inf(), item)
        pk = self.forward(item, [int(self.K)])[int(self.K)]
        pk = np.clip(pk, 1e-300, None)
        return np.log(pk / pk.sum())

    def _as_inf(self):
        b = self.base; b.K = np.inf
        return b

    def expected_steps(self, item, mask, k_max=300):
        """E[# candidates considered until the chain first sits on a word in
        `mask`] (truncated at k_max): the model's RT proxy."""
        if mask.sum() == 0:
            return float(k_max)
        surv = self.forward(item, [k_max], absorb=mask)
        return float(1.0 + surv.sum())

    def sample_trace(self, item, rng, K=None):
        """One simulated chain: list of (proposal, accepted?, current word)."""
        K = K or int(self.K)
        C, q, lpi, lw = self._pieces(item)
        g, words = self.g, self.lex.words
        qn = q / q.sum()
        x = rng.choice(self.g.n, p=qn)
        trace = [(words[x], True, words[x])]
        for _ in range(K - 1):
            if rng.random() < self.rho:
                s, e = g.A.indptr[x], g.A.indptr[x + 1]
                if e == s:
                    trace.append((None, False, words[x])); continue
                y = g.col[s + rng.choice(e - s, p=g.G[s:e])]
                la = (lpi[y] - lpi[x] + g.logd[x] - g.logd[y]) if self.hastings else lw[y] - lw[x]
            else:
                y = rng.choice(self.g.n, p=qn)
                la = lw[y] - lw[x]
            acc = np.isfinite(lpi[y]) and np.log(rng.random()) < min(0.0, la)
            if acc:
                x = y
            trace.append((words[y], bool(acc), words[x]))
        return trace
