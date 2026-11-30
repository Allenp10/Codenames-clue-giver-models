"""One-step pragmatic speaker over a literal listener on the supplied board words."""
from dataclasses import dataclass

import numpy as np


DEFAULT_SCALE = 16  # Selected on the supplied validation split.


@dataclass
class SpeakerBoard:
    order: np.ndarray
    ceiling: np.ndarray
    mean_target_logit: np.ndarray
    target_weight: np.ndarray
    avoid: list
    neutral: list


class RSAGiver:
    def __init__(self, model, scale):
        self.base = model
        if not np.isfinite(scale) or not 0 < scale <= 64:
            raise ValueError("Listener scale must be positive and at most 64.")
        self.logits = scale * model.association
        self.weights = np.exp(self.logits)

    def prepare(self, board, base_space=None):
        space = self.base.prepare(board) if base_space is None else base_space
        targets = [self.base.word_index[w] for w in board.targets]
        mean_logit = self.logits[:, targets].mean(axis=1)
        target_weight = self.weights[:, targets].sum(axis=1)
        # Every other word has weight exp(scale * association) >= 1.
        # Dropping the nonnegative risk cost also makes this an upper bound.
        ceiling = mean_logit - np.log(target_weight + len(space.avoid) + len(space.neutral))
        order = space.order[np.argsort(-ceiling[space.order], kind="stable")]
        return SpeakerBoard(order, ceiling, mean_logit, target_weight, space.avoid, space.neutral)

    def _utility(self, ids, mean_target_logit, target_weight, avoid_ids, neutral_ids):
        avoid = self.weights[np.ix_(ids, avoid_ids)]
        neutral = self.weights[np.ix_(ids, neutral_ids)]
        z = target_weight + avoid.sum(axis=1) + neutral.sum(axis=1)
        risk = (avoid.max(axis=1, initial=0) + 0.5 * neutral.max(axis=1, initial=0)) / z
        return mean_target_logit - np.log(z) - risk

    def candidate_utilities(self, ids, targets, avoid, neutral):
        """Score only the requested clue IDs on a fixed-target board."""
        target_cols = np.ix_(ids, targets)
        return self._utility(ids, self.logits[target_cols].mean(axis=1),
                             self.weights[target_cols].sum(axis=1), avoid, neutral)

    def exhaustive(self, board):
        ids = board.order
        utilities = self._utility(ids, board.mean_target_logit[ids], board.target_weight[ids],
                                  board.avoid, board.neutral)
        i = int(utilities.argmax())
        return self.base.clues[ids[i]], float(utilities[i])

    def search(self, board, tolerance=0.0):
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("RSA tolerance must be a finite, nonnegative utility gap.")
        best, best_id = -np.inf, None
        for i, cid in enumerate(board.order, 1):
            avoid = self.weights[cid, board.avoid]
            neutral = self.weights[cid, board.neutral]
            z = board.target_weight[cid] + avoid.sum() + neutral.sum()
            risk = (avoid.max(initial=0) + 0.5 * neutral.max(initial=0)) / z
            utility = board.mean_target_logit[cid] - np.log(z) - risk
            if utility > best:
                best, best_id = utility, cid
            if i == len(board.order) or board.ceiling[board.order[i]] - best <= tolerance:
                return self.base.clues[best_id], float(best), i
