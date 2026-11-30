import unittest
from unittest.mock import patch

import numpy as np

from experiments.compare_sampling import ranked_trials
from cluegiver.model import Board, ClueGiver
from cluegiver.sampling import MODELS, SampledGiver, softmax


class LocalSamplingTests(unittest.TestCase):
    def setUp(self):
        training = [
            Board(("fall",), ("rock",), ("stone",), "slip"),
            Board(("fall",), (), (), "slip"),
            Board(("fall", "drop"), (), (), "tumble"),
            Board(("drop",), (), (), "rock"),
            Board(("rock",), (), (), "stone"),
        ]
        self.base = ClueGiver(training)
        self.giver = SampledGiver(self.base)
        self.board = Board(("fall", "drop"), ("rock",), (), "stone")
        self.rng = np.random.default_rng(10)

    def test_only_target_postings_used_and_reference_hidden(self):
        with patch.object(self.base, "prepare", side_effect=AssertionError("full-vocabulary lookup")):
            pool = self.giver.pool(self.board)
            self.assertEqual({self.base.clues[i] for i in pool.ids}, {"slip", "tumble"})
            sample = pool.draw(self.rng, 100)[0]
            self.assertEqual(len(set(sample)), 2)
            for name in MODELS:
                clue, _, checks = self.giver.choose(pool, sample, name, self.rng)
                self.assertIn(clue, ("slip", "tumble"))
                self.assertLessEqual(checks, 2)
        # Mixing per-target posting frequencies, with the blocked "rock" removed.
        expected = {"slip": 2/3, "tumble": 1/3 + 1/2}
        for cid, weight in zip(pool.ids, pool.weights):
            self.assertAlmostEqual(weight, expected[self.base.clues[cid]])

    def test_evaluation_and_deployment_agree(self):
        pool = self.giver.pool(self.board)
        samples = pool.draw(self.rng, 2, 10)
        ids, ceilings, scores = ranked_trials(self.giver, pool, samples)
        for sample, order, upper, row in zip(samples, ids, ceilings, scores):
            actual_order, actual_upper = self.giver.ranked(pool, sample)
            np.testing.assert_array_equal(order, actual_order)
            np.testing.assert_allclose(upper, actual_upper)
            np.testing.assert_allclose(row, self.base.full_scores(order, upper, pool.avoid, pool.neutral))
            best = self.giver.choose(pool, sample, "sample-max", self.rng)
            exact = self.giver.choose(pool, sample, "sample-threshold", self.rng, tolerance=0)
            self.assertEqual(best[:2], exact[:2])
            approx = self.giver.choose(pool, sample, "sample-threshold", self.rng, tolerance=.05)
            self.assertLessEqual(best[1] - approx[1], .05 + 1e-12)

    def test_sampling_limits(self):
        pool = self.giver.pool(self.board)
        with self.assertRaises(ValueError):
            pool.draw(self.rng, 0)
        sample = pool.draw(self.rng, 1)[0]
        for method in MODELS:
            self.assertEqual(self.giver.choose(pool, sample, method, self.rng)[0], self.base.clues[sample[0]])
        np.testing.assert_allclose(softmax(np.array([-0.8, 0.7]), 0), [0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "No eligible"):
            self.giver.pool(Board(("rock",), ("stone",), ()))


if __name__ == "__main__":
    unittest.main()
