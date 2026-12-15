"""Two models of how a Codenames clue-giver picks a one-word clue.

Both models share the SAME goal (computational level, Marr):
    give the clue c whose literal guesser L0 is most likely to pick all
    targets, and not the assassin.
They differ only in HOW the clue-giver finds such a clue (algorithmic level):

  Model A  ExactSpeaker     -- exact Bayesian/Boltzmann choice over the WHOLE
                               lexicon (~11.5k words): P(c) ∝ exp(β U(c) + ω f(c)).
  Model B  SamplingSpeaker  -- generate-and-test: retrieve K candidates from
                               associative memory, starting from one target at
                               a time, then pick among them with exp(β U(c)).
                               K = 1 is pure free association (ignores the board),
                               K -> ∞ approaches an exact speaker with an
                               associative prior.

Notation (see PDF):
  board  B = targets T ∪ assassins A ∪ bystanders/other words D
  L0(w | c) = exp(λ sim(c,w)) / Σ_{w'∈B} exp(λ sim(c,w'))        literal guesser
  L1(w | c) ∝ S0(c | w),  S0(c | w) = exp(λ sim(c,w)) / Σ_{c'} exp(λ sim(c',w))
                                                               pragmatic (RSA) guesser
  P_win(c)  = P(L0 picks all n targets in its first n picks, w/o replacement)
  U(c)      = log P_win(c) − κ · Σ_{a∈A} L(a | c),   L = L0 or L1
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from semantics import Lexicon, legal_candidates


# --------------------------------------------------------------------- items
@dataclass
class Item:
    """One clue-giving situation (one turn, targets already chosen)."""
    targets: list
    bystanders: list
    assassins: list = field(default_factory=list)
    clues: dict = field(default_factory=dict)       # human clue -> count
    meta: dict = field(default_factory=dict)

    # filled by prepare()
    cand: np.ndarray = None      # lexicon ids of legal candidate clues (C,)
    S: np.ndarray = None         # cos sim, (C, |B|), columns = targets|assassins|bystanders
    clue_pos: np.ndarray = None  # positions (in cand) of the human clues
    clue_w: np.ndarray = None    # counts
    n_oov: int = 0               # human clues we cannot score (not in lexicon)
    S_vec: np.ndarray = None     # same, always in the word-vector space (for measures)
    Wq: np.ndarray = None        # SWOW P(c | t), (T, C), renormalised over legal clues

    @property
    def board(self):
        return list(self.targets) + list(self.assassins) + list(self.bystanders)

    def prepare(self, lex: Lexicon, cache=None):
        key = tuple(sorted(self.board))
        if cache is not None and key in cache:
            self.cand = cache[key]
        else:
            self.cand = legal_candidates(lex, self.board)
            if cache is not None:
                cache[key] = self.cand
        bids = lex.ids(self.board)
        self.S = lex.sim(self.cand, bids).astype(np.float32)
        self.S_vec = self.S if lex.space == "vec" else \
            lex.sim(self.cand, bids, E=lex.E_vec).astype(np.float32)
        W = lex.swow_rows(lex.ids(self.targets), self.cand)
        if W is not None:
            tot = W.sum(axis=1, keepdims=True)
            self.Wq = np.where(tot > 0, W / np.maximum(tot, 1e-300), np.nan)
        pos = {c: i for i, c in enumerate(self.cand)}
        cp, cw, self.n_oov = [], [], 0
        for w, n in self.clues.items():
            i = lex.idx.get(w)
            if i is not None and i in pos:
                cp.append(pos[i]); cw.append(n)
            else:
                self.n_oov += n
        self.clue_pos = np.array(cp, dtype=int)
        self.clue_w = np.array(cw, dtype=float)
        return self


# ------------------------------------------------------------------- helpers
def logsumexp(x, axis=None):
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else out.item()


def literal_listener(S, lam, pragmatic=False):
    """L0(w | c) for every candidate c (rows) and board word w (columns).
    pragmatic=True gives the RSA guesser L1(w | c) ∝ S0(c | w), where the
    literal speaker S0 normalises over all candidate clues: this is L0 with
    a per-board-word penalty log Z_w for words that 'attract' many clues."""
    z = lam * S
    if pragmatic:
        zm = z.max(axis=0, keepdims=True)
        z = z - (zm + np.log(np.exp(z - zm).sum(axis=0, keepdims=True)))   # log S0(c|w)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def p_all_targets_first(P, n):
    """Exact P(the first n picks of L0 are exactly the n targets), sampling
    without replacement. Targets are the first n columns of P. Sums over the
    n! orders, fine for n <= 5."""
    if n == 1:
        return P[:, 0]
    total = np.zeros(P.shape[0])
    for order in itertools.permutations(range(n)):
        prob = np.ones(P.shape[0])
        used = np.zeros(P.shape[0])
        for t in order:
            prob = prob * P[:, t] / np.clip(1.0 - used, 1e-12, None)
            used = used + P[:, t]
        total += prob
    return total


def utility(item: Item, lam, kappa=0.0, listener="L0"):
    """U(c) for every legal candidate clue of the item. The two listener terms
    (log P_win and the assassin mass) depend only on lam, so they are cached on
    the item: with lam fixed, a fit never recomputes the listener."""
    key = (float(lam), listener, id(item.S))
    c = getattr(item, "_ucache", None)
    if c is None or c[0] != key:
        P = literal_listener(item.S, lam, pragmatic=(listener == "L1"))
        n, a = len(item.targets), len(item.assassins)
        lpw = np.log(np.clip(p_all_targets_first(P, n), 1e-300, None))
        pa = P[:, n:n + a].sum(axis=1) if a else np.zeros(len(lpw))
        c = item._ucache = (key, lpw, pa)
    if kappa and len(item.assassins):
        return c[1] - kappa * c[2]
    return c[1].copy()


# ===================================================================== MODELS
class ExactSpeaker:
    """Model A: exact softmax over the whole lexicon.

    log P(c) = β U(c) + ω f(c) − log Σ_{c'∈V} exp(β U(c') + ω f(c'))
    f = z-scored log word frequency (a lexical-accessibility prior).
    """
    name = "A: exact"
    param_names = ("lam", "beta", "omega", "kappa")

    def __init__(self, lex: Lexicon, lam=10.0, beta=1.0, omega=0.5, kappa=0.0,
                 listener="L0", **_):
        self.lex, self.listener = lex, listener
        self.p = dict(lam=lam, beta=beta, omega=omega, kappa=kappa)

    def logp(self, item: Item):
        p = self.p
        s = p["beta"] * utility(item, p["lam"], p["kappa"], self.listener) \
            + p["omega"] * self.lex.logfreq[item.cand]
        return s - logsumexp(s)

    def sample(self, item: Item, rng, size=1):
        pr = np.exp(self.logp(item))
        return [self.lex.words[item.cand[i]] for i in rng.choice(len(pr), size, p=pr)]


class SamplingSpeaker:
    """Model B: approximate inference by generate-and-test (K samples).

      1. repeat K times: pick a target t uniformly, retrieve c_k ~ q(· | t)
      2. choose c_k with probability ∝ exp(β U(c_k))

    Marginal choice probability (exact identity, estimated by Monte Carlo):
      P_K(c) = K q(c) E[ w(c) / (w(c) + Σ_{j=1}^{K-1} w(c_j)) ],  c_j ~ q,
      w(c) = exp(β U(c)).
    K = 1  -> P(c) = q(c)           (pure association, board is ignored)
    K = ∞  -> P(c) ∝ q(c) w(c)      (exact inference under an associative prior)
    """
    name = "B: sampling"
    param_names = ("lam", "beta", "alpha", "omega", "kappa", "eps")
    fallback = "vec"      # similarity inside the eps part of memory: "vec" (word vectors) or
                          # "swow" (the same SWOW space the listener uses: all-SWOW memory)

    def __init__(self, lex: Lexicon, K=8, lam=10.0, beta=1.0, alpha=10.0,
                 omega=0.5, kappa=0.0, eps=0.1, listener="L0", seed_mode="one",
                 retrieval="auto", n_mc=256, seed=0):
        """seed_mode 'one' : think of ONE target, retrieve its associate (mixture)
           seed_mode 'both': retrieve from all targets jointly (compound cue,
                             product of the per-target distributions, as in SAM)
           retrieval 'swow': q(c|t) = (1-ε) SWOW(t→c) + ε q_vec(c|t)
           retrieval 'vec' : q(c|t) = q_vec(c|t) ∝ exp(α s_vec(c,t) + ω f(c))"""
        self.lex, self.K, self.n_mc, self.seed = lex, K, n_mc, seed
        self.listener, self.seed_mode = listener, seed_mode
        self.retrieval = ("swow" if lex.W is not None else "vec") if retrieval == "auto" else retrieval
        self.p = dict(lam=lam, beta=beta, alpha=alpha, omega=omega, kappa=kappa, eps=eps)
        self._u = {}   # common random numbers per item -> smooth-ish likelihood

    def log_q(self, item: Item):
        """log q(c | T) over the item's legal candidate clues."""
        p, n = self.p, len(item.targets)
        Sf = item.S if self.fallback == "swow" else item.S_vec
        logits = p["alpha"] * Sf[:, :n] + p["omega"] * self.lex.logfreq[item.cand][:, None]
        logits = logits - logits.max(axis=0, keepdims=True)
        q = np.exp(logits); q /= q.sum(axis=0, keepdims=True)          # (C, T)
        if self.retrieval == "swow" and item.Wq is not None:
            Wt = item.Wq.T                                              # (C, T)
            has = ~np.isnan(Wt[0])                                      # target is a SWOW cue
            q[:, has] = (1 - p["eps"]) * Wt[:, has] + p["eps"] * q[:, has]
        if self.seed_mode == "both" and n > 1:
            lq = np.log(np.clip(q, 1e-300, None)).mean(axis=1)          # geometric mean
            return lq - logsumexp(lq)
        return np.log(q.mean(axis=1) + 1e-300)

    def _uniforms(self, item, K):
        key = (id(item), K)
        if key not in self._u:
            rng = np.random.default_rng(self.seed + len(self._u))
            self._u[key] = rng.random((self.n_mc, max(K - 1, 1)))
        return self._u[key]

    def logp(self, item: Item):
        p, K = self.p, self.K
        logq = self.log_q(item)
        if K == 1:
            return logq
        bu = p["beta"] * utility(item, p["lam"], p["kappa"], self.listener)
        if not np.isfinite(K):                       # K -> infinity limit
            s = logq + bu
            return s - logsumexp(s)
        q = np.exp(logq - logsumexp(logq))
        cdf = np.cumsum(q); cdf /= cdf[-1]
        draws = np.searchsorted(cdf, self._uniforms(item, K))   # (M, K-1)
        # log of the competitors' summed weight, computed stably in log space
        lw = bu - bu.max()
        d = lw[draws]
        dm = d.max(axis=1, keepdims=True)
        logS = (dm + np.log(np.exp(d - dm).sum(axis=1, keepdims=True)))[:, 0]   # (M,)
        # g(w) = E_m[w / (w + S_m)] is smooth and monotone in log w, so
        # evaluate it on a grid and interpolate (error ~1e-3, ~50x faster)
        grid = np.linspace(min(lw.min(), logS.min() - 30), 0.0, 128)
        lg = -np.logaddexp(0.0, logS[None, :] - grid[:, None])   # log w/(w+S)
        lg = logsumexp(lg, axis=1) - np.log(len(logS))
        ratio = np.exp(np.interp(lw, grid, lg))
        pk = K * q * ratio
        pk = np.clip(pk, 1e-300, None)
        return np.log(pk / pk.sum())                # renormalise MC error

    def sample(self, item: Item, rng, size=1, return_candidates=False):
        p = self.p
        q = np.exp(self.log_q(item)); q /= q.sum()
        bu = p["beta"] * utility(item, p["lam"], p["kappa"], self.listener)
        K = 10_000 if not np.isfinite(self.K) else self.K
        out = []
        for _ in range(size):
            c = rng.choice(len(q), K, p=q)
            w = np.exp(bu[c] - bu[c].max())
            pick = c[rng.choice(K, p=w / w.sum())]
            out.append((self.lex.words[item.cand[pick]],
                        [self.lex.words[item.cand[i]] for i in c]) if return_candidates
                       else self.lex.words[item.cand[pick]])
        return out

    def expected_search_length(self, item: Item, theta, k_max=200):
        """Satisficing variant: keep sampling until U(c) > theta (or k_max).
        Returns E[#samples] -- the model's prediction for clue response time."""
        p = self.p
        q = np.exp(self.log_q(item)); q /= q.sum()
        U = utility(item, p["lam"], p["kappa"], self.listener)
        ps = float(q[U > theta].sum())
        if ps <= 0:
            return float(k_max)
        return (1 - (1 - ps) ** k_max) / ps


# ============================================================ fit & evaluate
def neg_loglik(model, items):
    nll = 0.0
    for it in items:
        if len(it.clue_pos):
            nll -= float(np.dot(it.clue_w, model.logp(it)[it.clue_pos]))
    return nll


def fit(model, items, free, bounds=None, maxiter=400, verbose=False):
    """Maximum-likelihood fit of the parameters named in `free`
    (positive ones are optimised on the log scale)."""
    from scipy.optimize import minimize
    pos = {"lam", "beta", "alpha", "kappa"}
    unit = {"eps"}                                      # (0,1) -> logit scale

    def to_x(k, v):
        if k in pos:
            return np.log(max(v, 1e-3))
        if k in unit:
            v = min(max(v, 1e-4), 1 - 1e-4)
            return np.log(v / (1 - v))
        return v

    x0 = np.array([to_x(k, model.p[k]) for k in free])

    def unpack(x):
        for k, v in zip(free, x):
            model.p[k] = float(np.exp(v)) if k in pos else \
                float(1 / (1 + np.exp(-v))) if k in unit else float(v)

    def f(x):
        unpack(x)
        v = neg_loglik(model, items)
        if verbose:
            print(dict(model.p), round(v, 2))
        return v

    # explicit initial simplex: scipy's default step is 5% of x0 (or 0.00025
    # when x0 == 0), far too small for log-scale parameters starting at 1
    simplex = np.vstack([x0] + [x0 + 0.5 * np.eye(len(x0))[i] for i in range(len(x0))])
    res = minimize(f, x0, method="Nelder-Mead",
                   options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-2,
                                initial_simplex=simplex))
    unpack(res.x)
    model.fit_info = dict(nit=int(res.nit), nfev=int(res.nfev), converged=bool(res.success))
    return res.fun


def evaluate(model, items, ks=(1, 5, 10)):
    """Log-likelihood, top-k hit rates and mean rank of human clues."""
    n = nll = 0.0
    hits = {k: 0.0 for k in ks}
    ranks = []
    for it in items:
        if not len(it.clue_pos):
            continue
        lp = model.logp(it)
        order = np.argsort(-lp)
        rank = np.empty(len(lp), int); rank[order] = np.arange(1, len(lp) + 1)
        for pos, w in zip(it.clue_pos, it.clue_w):
            n += w; nll -= w * lp[pos]
            ranks += [rank[pos]] * int(w)
            for k in ks:
                hits[k] += w * (rank[pos] <= k)
    return dict(n=int(n), nll=nll, ll_per_clue=-nll / n,
                **{f"top{k}": hits[k] / n for k in ks},
                median_rank=float(np.median(ranks)))
