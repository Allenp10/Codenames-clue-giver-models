import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cluegiver.model import Board
from cluegiver.simulate_rsa import CONDITIONS, select_boards, simulate


class SimulationDesignTests(unittest.TestCase):
    def setUp(self):
        self.boards = [
            Board(("fall", "drop"), ("rock",), (), "tumble"),
            Board(("drop", "fall"), ("rock",), (), "slip"),
            Board(("rock",), (), ("drop",), "stone"),
        ]

    def test_board_design_ignores_reference_and_word_order(self):
        rows, unique = select_boards(self.boards, 2, np.random.default_rng(1))
        self.assertEqual((rows, unique), ([1, 3], 2))

    def test_complete_reproducible_choices_and_summaries(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            summary = simulate(self.boards, [1, 3], 17, 3, path)
            choices = path / "choices.csv.gz"
            first = choices.read_bytes()
            with gzip.open(choices, "rt") as stream:
                records = list(csv.DictReader(stream))
            simulate(self.boards, [1, 3], 17, 3, path)
            self.assertEqual(first, choices.read_bytes())
        keys = {(r["speaker"], r["beta"], r["budget"], r["replicate"], r["train_row"]) for r in records}
        self.assertEqual(len(keys), len(records))
        self.assertEqual(len(keys), len(CONDITIONS) * 3 * 2)
        self.assertEqual(len(summary), len(CONDITIONS))
        for stats in summary:
            subset = [r for r in records if (r["speaker"], r["beta"], r["budget"]) ==
                      (stats["speaker"], str(stats["beta"]), str(stats["budget"]))]
            outside = [r["synthetic_clue"] == "stone" if r["train_row"] == "1"
                       else r["synthetic_clue"] != "stone" for r in subset]
            self.assertAlmostEqual(stats["outside_local_pool"], np.mean(outside))
