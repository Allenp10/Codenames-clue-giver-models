"""Probabilistic RSA speakers conditional on a supplied set of intended targets."""
import numpy as np

from .sampling import SampledGiver, softmax


GLOBAL = "rsa-global"
LOCAL = "rsa-local"
IMPORTANCE = "rsa-importance"
SPEAKERS = (GLOBAL, LOCAL, IMPORTANCE)
DEFAULT_SPEAKER_BETA = 1.
DEFAULT_FLOOR = 1e-4


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


class RSATurn:
    """A fixed board with shared utilities, uniform clue prior and target-cued proposal.

    Clue IDs are indices in the training vocabulary. The two sampled speakers draw
    occurrences with replacement, so repeated clues contribute once per occurrence.
    """

    def __init__(self, giver, board, beta=DEFAULT_SPEAKER_BETA, floor=DEFAULT_FLOOR):
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("Speaker beta must be finite and nonnegative.")
        if not np.isfinite(floor) or not 0 < floor <= 1:
            raise ValueError("Proposal floor must be positive and at most one.")
        self.giver = giver
        self.beta = beta
        self.pool = SampledGiver(giver.base).pool(board, allow_empty=True)
        base = giver.base
        visible = board.targets + board.avoid + board.neutral
        legal = np.ones(len(base.clues), dtype=bool)
        legal[[base.clue_index[w] for w in visible if w in base.clue_index]] = False
        self.valid = np.flatnonzero(legal)
        if not len(self.valid):
            raise ValueError("No eligible clues.")
        self.q = legal.astype(float) / len(self.valid)
        if len(self.pool.ids):
            self.q *= floor
            self.q[self.pool.ids] += (1 - floor) * self.pool.weights / self.pool.weights.sum()
        self._cdf = self.q[self.valid].cumsum()
        self._cdf[-1] = 1.

    def _draw(self, rng, size):
        return self.valid[np.searchsorted(self._cdf, rng.random(size), side="right")]

    def _log_weights(self, ids, method, *, center=None):
        # Score each unique clue once, retaining multiplicities in the returned array.
        distinct, inverse = np.unique(ids, return_inverse=True)
        utilities = self.giver.candidate_utilities(distinct, self.pool.targets,
                                                   self.pool.avoid, self.pool.neutral)
        if center is None:
            center = utilities.max()
        # A common offset cancels in softmax. Subtract before multiplying so
        # tied utilities retain their probability mass even at very large beta.
        with np.errstate(over="ignore"):
            weights = self.beta * (utilities - center)
        if method == IMPORTANCE:
            # The uniform prior 1 / |valid| cancels in resampling.
            weights -= np.log(self.q[distinct])
        return weights[inverse.reshape(ids.shape)]

    def exact_log_probs(self):
        """Normalized log probabilities, aligned with self.valid."""
        scores = self._log_weights(self.valid, GLOBAL)
        return scores - np.logaddexp.reduce(scores)

    def generate(self, method, rng, budget=8):
        """Return the chosen clue ID and the IDs considered on this turn."""
        if method == GLOBAL:
            return int(rng.choice(self.valid, p=np.exp(self.exact_log_probs()))), self.valid
        if method not in (LOCAL, IMPORTANCE):
            raise ValueError(f"Unknown RSA speaker: {method}")
        _positive_integer(budget, "Sample size")
        ids = self._draw(rng, budget)
        if budget == 1:
            return int(ids[0]), ids
        probabilities = softmax(self._log_weights(ids, method), 1.)
        return int(rng.choice(ids, p=probabilities)), ids

    def log_probability(self, clue, method, *, budget=8, repeats=512, rng=None):
        """Log marginal choice probability; finite M > 1 uses conditional Monte Carlo.

        The supplied rng can be re-seeded for common draws across parameter values.
        An ineligible or unseen clue has zero probability (-inf in log space).
        """
        if method not in SPEAKERS:
            raise ValueError(f"Unknown RSA speaker: {method}")
        if method != GLOBAL:
            _positive_integer(budget, "Sample size")
            _positive_integer(repeats, "Monte Carlo repeats")
        cid = self.giver.base.clue_index.get(clue)
        if cid is None or self.q[cid] == 0:
            return -np.inf
        if method == GLOBAL:
            return float(self.exact_log_probs()[np.searchsorted(self.valid, cid)])
        log_q = np.log(self.q[cid])
        if budget == 1:
            return float(log_q)
        if rng is None:
            rng = np.random.default_rng()
        q = self.q[cid]
        if len(self.valid) == 1 or q == 1.:
            return 0.
        observed_utility = self.giver.candidate_utilities(
            np.array([cid]), self.pool.targets, self.pool.avoid, self.pool.neutral)[0]
        observed = -log_q if method == IMPORTANCE else 0.
        # P(select c) = P(at least one c) * E[share of weight on c | c was drawn].
        # Every replicate is bounded by the probability of retrieving c.
        log_miss = np.log1p(-q)
        hit = -np.expm1(budget * log_miss)
        others = self.valid[self.valid != cid]
        other_cdf = self.q[others].cumsum()
        other_cdf /= other_cdf[-1]
        batch_size = max(1, 65536 // (budget - 1))
        total = -np.inf
        for start in range(0, repeats, batch_size):
            size = min(batch_size, repeats - start)
            # First success in M draws, conditional on a hit (truncated geometric).
            misses = np.floor(np.log1p(-rng.random(size) * hit) / log_miss).astype(int)
            remaining = np.maximum(0, budget - 1 - misses)
            copies = 1 + rng.binomial(remaining, q)
            counts = budget - copies
            cols = np.arange(counts.max())
            rivals = others[np.searchsorted(other_cdf, rng.random((size, len(cols))), side="right")]
            weights = self._log_weights(rivals, method, center=observed_utility)
            log_rivals = np.logaddexp.reduce(weights, axis=1, where=cols < counts[:, None],
                                             initial=-np.inf)
            log_share = -np.logaddexp(0., log_rivals - (observed + np.log(copies)))
            total = np.logaddexp(total, np.logaddexp.reduce(log_share))
        return float(np.log(hit) + min(0., total - np.log(repeats)))
