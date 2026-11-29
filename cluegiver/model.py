"""Train a word-association table and search for a clue for a fixed target set."""
import ast
import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data" / "clue_generation_task"
PROMPT = re.compile(r"black: (\[.*?\]), tan: (\[.*?\]), targets: (\[.*?\])")


@dataclass(frozen=True)
class Board:
    targets: tuple
    avoid: tuple
    neutral: tuple
    reference: str = ""


def load_split(split):
    boards = []
    with (DATA / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            match = PROMPT.fullmatch(row["base_text"])
            if not match:
                raise ValueError(f"Unrecognized board in {split} row {len(boards) + 1}")
            avoid, neutral, targets = (tuple(ast.literal_eval(group)) for group in match.groups())
            boards.append(Board(targets, avoid, neutral, row["output"].strip().casefold()))
    return boards


@dataclass
class SearchSpace:
    order: np.ndarray
    ceiling: np.ndarray
    avoid: list
    neutral: list


class ClueGiver:
    def __init__(self, train):
        words = sorted({w for b in train for w in b.targets + b.avoid + b.neutral})
        self.word_index = {w: i for i, w in enumerate(words)}
        freq = Counter(b.reference for b in train if b.reference.isalpha())
        self.clues = sorted(freq)
        clue_index = {c: i for i, c in enumerate(self.clues)}
        counts = np.zeros((len(self.clues), len(words)))
        for b in train:
            if b.reference in clue_index:
                counts[clue_index[b.reference], [self.word_index[w] for w in b.targets]] += 1

        # Fraction of a clue's turns targeting each word, shrunk toward zero.
        direct = counts / np.array([freq[c] + 2 for c in self.clues])[:, None]
        # Give unseen pairs some support from words that attract similar human clues.
        profiles = counts / np.maximum(np.linalg.norm(counts, axis=0), 1)
        similarity = profiles.T @ profiles
        np.fill_diagonal(similarity, 0)
        neighbors = np.argsort(-similarity, axis=0, kind="stable")[:3]
        weights = np.take_along_axis(similarity, neighbors, axis=0)
        weights /= np.maximum(weights.sum(axis=0), 1e-12)
        self.association = 0.8 * direct + 0.2 * (direct[:, neighbors] * weights).sum(axis=1)
        self.clue_index = clue_index

    def prepare(self, board):
        words = board.targets + board.avoid + board.neutral
        if not board.targets or len(set(words)) != len(words):
            raise ValueError("Supply at least one target and list each board word only once.")
        unknown = sorted(set(words) - self.word_index.keys())
        if unknown:
            raise ValueError("Outside training board vocabulary: " + ", ".join(unknown))
        targets = [self.word_index[w] for w in board.targets]
        ceiling = self.association[:, targets].min(axis=1)
        for w in words:
            if w in self.clue_index:
                ceiling[self.clue_index[w]] = -np.inf
        order = np.argsort(-ceiling, kind="stable")
        order = order[np.isfinite(ceiling[order])]
        if not len(order):
            raise ValueError("No eligible clues.")
        return SearchSpace(order, ceiling, [self.word_index[w] for w in board.avoid],
                           [self.word_index[w] for w in board.neutral])

    def search(self, space, tolerance, trace=None):
        if not 0 <= tolerance <= 2:
            raise ValueError("Tolerance must be between 0 and 2 score points.")
        best_score = -np.inf
        best_id = None
        for i, candidate in enumerate(space.order):
            strengths = self.association[candidate]
            avoid = max((strengths[j] for j in space.avoid), default=0.0)
            neutral = max((strengths[j] for j in space.neutral), default=0.0)
            score = space.ceiling[candidate] - max(avoid, 0.5 * neutral)
            if score > best_score:
                best_score, best_id = score, candidate
            next_pos = i + 1
            gap = (max(0.0, space.ceiling[space.order[next_pos]] - best_score)
                   if next_pos < len(space.order) else 0.0)
            if trace is not None:
                trace.append((float(gap), self.clues[best_id], float(best_score)))
            if gap <= tolerance:
                return self.clues[best_id], float(best_score), next_pos
        raise AssertionError("Search did not terminate")

    def exhaustive(self, space):
        # Independent, vectorized scoring of every eligible candidate.
        strengths = self.association[space.order]
        avoid = strengths[:, space.avoid].max(axis=1, initial=0.0)
        neutral = strengths[:, space.neutral].max(axis=1, initial=0.0)
        scores = space.ceiling[space.order] - np.maximum(avoid, 0.5 * neutral)
        winner = int(scores.argmax())
        return self.clues[space.order[winner]], float(scores[winner])
