import math
import unittest

import numpy as np

from recsys.metrics import evaluate


class MetricsTest(unittest.TestCase):
    def test_empty_and_unjudged_groups(self):
        for result in (evaluate([], [], [], []), evaluate([1, 0], [0, 0], [0], [1])):
            self.assertEqual(
                result,
                {
                    "ndcg10": 0,
                    "recall100": 0,
                    "recall_pool": 0,
                    "oracle10": 0,
                    "hit10": 0,
                },
            )

    def test_macro_includes_retrieval_misses_and_skips_empty_targets(self):
        result = evaluate([1, 0, 2, 1], [1, 1, 0, 3], [0, 0, 0, 1], [2, 3, 5, 1])
        ideal = 1 + 1 / math.log2(3) + 0.5
        self.assertAlmostEqual(result["ndcg10"], 1 / ideal / 3)
        self.assertAlmostEqual(result["oracle10"], 1 / ideal / 3)
        self.assertAlmostEqual(result["recall100"], 1 / 9)
        self.assertAlmostEqual(result["recall_pool"], 1 / 9)
        self.assertAlmostEqual(result["hit10"], 1 / 3)

    def test_stable_descending_ranking(self):
        result = evaluate([3], [2], [0, 1, 1], [0.1, 0.1, 0.5])
        self.assertAlmostEqual(result["ndcg10"], 1.5 / (1 + 1 / math.log2(3)))
        self.assertEqual(result["oracle10"], 1)
        self.assertEqual(result["hit10"], 1)

    def test_cutoffs_and_missing_candidates(self):
        labels = np.zeros(101, dtype=np.uint8)
        labels[[9, 10, 99, 100]] = 1
        result = evaluate([101], [5], labels, np.zeros(101))
        ideal = sum(1 / math.log2(i + 1) for i in range(1, 6))
        self.assertAlmostEqual(result["ndcg10"], 1 / math.log2(11) / ideal)
        self.assertAlmostEqual(result["oracle10"], 1 - 1 / math.log2(6) / ideal)
        self.assertEqual(result["recall100"], 0.6)
        self.assertEqual(result["recall_pool"], 0.8)
        self.assertEqual(result["hit10"], 1)

    def test_ideal_clipped_at_ten(self):
        result = evaluate([12], [20], [1] * 12, [0] * 12)
        self.assertAlmostEqual(result["ndcg10"], 1)
        self.assertEqual(result["oracle10"], 1)
        self.assertEqual(result["recall100"], 0.6)

    def test_bad_inputs(self):
        for args in (
            ([2], [1], [1], [0]),
            ([2], [1], [1, 1], [0, 1]),
            ([1], [1], [2], [1]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                evaluate(*args)
