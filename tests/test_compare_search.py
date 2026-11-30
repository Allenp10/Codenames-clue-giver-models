import unittest
from unittest.mock import patch

from cluegiver.model import Board, ClueGiver
from cluegiver.rsa import RSAGiver
from experiments import compare_rsa, compare_search


class SearchEffortTests(unittest.TestCase):
    def test_fixed_budget_counts_only_eligible_clues(self):
        board = Board(("x",), (), (), "only")
        model = ClueGiver([board])
        with patch.object(compare_search, "load_split", return_value=[board]):
            rows, _ = compare_search.benchmark(model, "val")
        self.assertTrue(all(r["checks"] == 1 for r in rows))
        rows = compare_rsa.evaluate(model, RSAGiver(model, 16), "val", [board])
        self.assertTrue(all(r["checked"] == 1 for r in rows))

    def test_lottery_brackets_actual_work(self):
        # Eligible counts differ by board, and adaptive effort exceeds four on average.
        rows = []
        for checks, eligible in [(1, 1), (10, 12)]:
            for policy, cost in [("fixed 1", 1), ("fixed 4", min(4, eligible)),
                                 ("fixed all", eligible), ("adaptive 0", checks)]:
                rows.append(dict(split="val", targets=1, policy=policy, checks=cost,
                                 loss=0., agreement=1, reference_match=0))
        matched = [r for r in compare_search.summarize(rows) if r["policy"].startswith("matched")]
        self.assertTrue(matched)
        self.assertTrue(all(r["checks"] == 5.5 for r in matched))
