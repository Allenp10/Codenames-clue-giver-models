"""Local, target-cued retrieval and three decision rules for sampled clues."""
from dataclasses import dataclass

import numpy as np


MODELS = ("sample-max", "sample-threshold", "sample-softmax")
DEFAULT_BUDGET = 8
DEFAULT_BETA = 4  # Validation fit at the default retrieval budget.


def softmax(scores, beta):
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("Inverse temperature must be finite and nonnegative.")
    weights = np.exp((scores - scores.max(axis=-1, keepdims=True)) * beta)
    return weights / weights.sum(axis=-1, keepdims=True)


@dataclass
class LocalPool:
    ids: np.ndarray
    weights: np.ndarray
    targets: list
    avoid: list
    neutral: list

    def draw(self, rng, budget, repeats=1):
        """Weighted samples without replacement, returned in draw order."""
        if budget < 1:
            raise ValueError("Sample size must be positive.")
        k = min(budget, len(self.ids))
        # Independent exponential clocks implement successive weighted sampling.
        times = rng.exponential(size=(repeats, len(self.ids))) / self.weights
        top = np.argpartition(times, k - 1, axis=1)[:, :k]
        times_top = np.take_along_axis(times, top, axis=1)
        ordered = np.take_along_axis(top, times_top.argsort(axis=1), axis=1)
        return self.ids[ordered]


class SampledGiver:
    def __init__(self, base):
        self.base = base

    def pool(self, board, *, allow_empty=False):
        self.base.validate_board(board)
        base = self.base
        targets = [base.word_index[w] for w in board.targets]
        blocked = {base.clue_index[w] for w in board.targets + board.avoid + board.neutral
                   if w in base.clue_index}
        mass = {}
        for t in targets:
            ids, weights = base.target_postings[t]
            for cid, weight in zip(ids, weights):
                if cid not in blocked:
                    mass[cid] = mass.get(cid, 0.) + weight
        if not mass and not allow_empty:
            raise ValueError("No eligible training clues were observed for these targets.")
        ids = np.array(sorted(mass), dtype=int)
        return LocalPool(ids, np.array([mass[i] for i in ids]), targets,
                         [base.word_index[w] for w in board.avoid],
                         [base.word_index[w] for w in board.neutral])

    def ranked(self, pool, sample):
        # Work here and in the decision rule scales with the sample size.
        ids = np.sort(sample)  # alphabetical tie-break after ordering by ceiling
        ceilings = self.base.association[np.ix_(ids, pool.targets)].min(axis=1)
        rank = np.argsort(-ceilings, kind="stable")
        return ids[rank], ceilings[rank]

    def choose(self, pool, sample, method, rng, tolerance=0.5, beta=DEFAULT_BETA):
        ids, ceilings = self.ranked(pool, sample)
        if method == "sample-threshold":
            return self.base.search_ranked(ids, ceilings, pool.avoid, pool.neutral, tolerance)
        scores = self.base.full_scores(ids, ceilings, pool.avoid, pool.neutral)
        if method == "sample-max":
            i = scores.argmax()
        elif method == "sample-softmax":
            i = rng.choice(len(ids), p=softmax(scores, beta))
        else:
            raise ValueError(f"Unknown sampling method: {method}")
        return self.base.clues[ids[i]], float(scores[i]), len(ids)
