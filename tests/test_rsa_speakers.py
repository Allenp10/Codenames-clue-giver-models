import itertools
import unittest
from unittest.mock import patch

import numpy as np

from cluegiver.model import Board, ClueGiver
from cluegiver.rsa import RSAGiver
from cluegiver.rsa_speakers import GLOBAL, IMPORTANCE, LOCAL, RSATurn


class RSASpeakerTests(unittest.TestCase):
    def setUp(self):
        training = [Board(("fall",), ("rock",), ("stone",), "slip")] * 4 + [
            Board(("fall", "drop"), (), (), "tumble"),
            Board(("drop",), (), (), "rock"),
            Board(("rock",), (), (), "pebble"),
            Board(("rock",), (), (), "fall"),
        ]
        self.base = ClueGiver(training)
        self.giver = RSAGiver(self.base, scale=6)
        self.board = Board(("fall", "drop"), ("rock",), ("stone",))
        self.turn = RSATurn(self.giver, self.board, beta=1.5, floor=.3)

    def test_exact_normalization_and_legacy_utility(self):
        space = self.giver.prepare(self.board)
        expected_clue, expected_utility, _ = self.giver.search(space)
        ids = self.turn.valid
        pool = self.turn.pool
        utility = self.giver.candidate_utilities(ids, pool.targets, pool.avoid, pool.neutral)
        self.assertEqual(expected_clue, self.base.clues[ids[utility.argmax()]])
        self.assertAlmostEqual(expected_utility, utility.max())
        log_probs = self.turn.exact_log_probs()
        np.testing.assert_allclose(np.exp(log_probs).sum(), 1.)
        np.testing.assert_allclose(log_probs - log_probs[0], 1.5 * (utility - utility[0]))
        np.testing.assert_allclose(np.exp(RSATurn(self.giver, self.board, beta=0).exact_log_probs()),
                                   np.full(len(ids), 1 / len(ids)))
        for cid, log_p in zip(ids, log_probs):
            self.assertAlmostEqual(self.turn.log_probability(self.base.clues[cid], GLOBAL), log_p)

    def test_one_draw_and_proposal_support(self):
        q = self.turn.q
        ids = self.base.clue_index
        # Each target supplies a unit of mass before removing the banned "rock".
        expected_slip = .7 * (.8 / 1.5) + .3 / 3
        self.assertAlmostEqual(q[ids["slip"]], expected_slip)
        self.assertAlmostEqual(q[ids["pebble"]], .3 / 3)
        self.assertEqual(q[ids["fall"]], 0)
        self.assertEqual(q[ids["rock"]], 0)
        for name in (LOCAL, IMPORTANCE):
            for cid in self.turn.valid:
                log_p = self.turn.log_probability(self.base.clues[cid], name, budget=1)
                self.assertAlmostEqual(np.exp(log_p), q[cid])
            for clue in ("missing", "fall"):
                self.assertEqual(self.turn.log_probability(clue, name), -np.inf)
            with patch.object(self.giver, "candidate_utilities", side_effect=AssertionError):
                cid, sample = self.turn.generate(name, np.random.default_rng(42), budget=1)
                self.assertEqual(cid, sample[0])

    def test_proposal_only_uses_targets_and_legality(self):
        other = Board(self.board.targets, self.board.neutral, self.board.avoid, "different")
        np.testing.assert_array_equal(self.turn.q, RSATurn(self.giver, other, floor=.3).q)
        empty = RSATurn(self.giver, Board(("stone",), (), ()))
        np.testing.assert_allclose(empty.q[empty.valid], 1 / len(empty.valid))

    def test_finite_budget_matches_enumeration_and_generation(self):
        ids = self.turn.valid
        q = self.turn.q[ids]
        exact = np.exp(self.turn.exact_log_probs())
        budget = 3
        for name in (LOCAL, IMPORTANCE):
            w = exact if name == LOCAL else exact / q
            expected = np.zeros(len(ids))
            for draw in itertools.product(range(len(ids)), repeat=budget):
                counts = np.bincount(draw, minlength=len(ids))
                weighted = counts * w
                expected += np.prod(q[list(draw)]) * weighted / weighted.sum()
            estimated = [np.exp(self.turn.log_probability(self.base.clues[cid], name, budget=budget,
                                                          repeats=40000, rng=np.random.default_rng(1)))
                         for cid in ids]
            np.testing.assert_allclose(estimated, expected, atol=.006)
            rng = np.random.default_rng(42)
            choices = [self.turn.generate(name, rng, budget)[0] for _ in range(6000)]
            actual = np.bincount(choices, minlength=len(self.base.clues))[ids] / len(choices)
            np.testing.assert_allclose(actual, expected, atol=.024)

    def test_large_budget_limits(self):
        ids = self.turn.valid
        exact = np.exp(self.turn.exact_log_probs())
        local_limit = self.turn.q[ids] * exact
        local_limit /= local_limit.sum()
        self.assertGreater(abs(local_limit - exact).max(), .02)
        for method, limit in ((IMPORTANCE, exact), (LOCAL, local_limit)):
            for cid, probability in zip(ids, limit):
                log_p = self.turn.log_probability(self.base.clues[cid], method, budget=10000,
                                                  repeats=128, rng=np.random.default_rng(11))
                self.assertAlmostEqual(np.exp(log_p), probability, delta=.003)

    def test_sampled_generation_only_scores_retrieved_clues(self):
        with patch.object(self.giver, "candidate_utilities", wraps=self.giver.candidate_utilities) as score:
            _, draw = self.turn.generate(IMPORTANCE, np.random.default_rng(42), budget=8)
            np.testing.assert_array_equal(score.call_args.args[0], np.unique(draw))
            self.assertGreater(len(draw), len(np.unique(draw)))

    def test_invalid_settings(self):
        for kwargs in ({"beta": -1}, {"floor": 0}, {"floor": np.nan}):
            with self.assertRaises(ValueError):
                RSATurn(self.giver, self.board, **kwargs)
        with self.assertRaises(ValueError):
            self.turn.generate(LOCAL, np.random.default_rng(1), budget=0)
        with self.assertRaises(ValueError):
            self.turn.log_probability("slip", IMPORTANCE, repeats=0)

    def test_single_replicate_is_bounded_by_retrieval_probability(self):
        train = [Board(("x",), ("y",), (), "alpha")] * 4 + [Board(("y",), ("x",), (), "bravo")]
        turn = RSATurn(RSAGiver(ClueGiver(train), 16), train[0], floor=.5, beta=5)
        for method in (LOCAL, IMPORTANCE):
            for seed in range(20):
                p = np.exp(turn.log_probability("alpha", method, budget=4, repeats=1,
                                                rng=np.random.default_rng(seed)))
                self.assertLessEqual(p, 1 - (1 - .75) ** 4 + 1e-14)
                self.assertGreater(p, 0)

    def test_exact_ties_at_large_beta(self):
        train = [Board(("a",), ("b",), (), clue) for clue in ("first", "second")]
        turn = RSATurn(RSAGiver(ClueGiver(train), 16), train[0], beta=1e20)
        np.testing.assert_allclose(np.exp(turn.exact_log_probs()), [.5, .5])
