import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from recsys.metrics import evaluate
from recsys.research.paired import compare, paired_result, per_query, write_reference


class PairedTest(unittest.TestCase):
    def test_per_query_ties_empty_groups_and_cutoff(self):
        sizes = np.array([3, 0, 1, 11, 1], dtype=np.int32)
        targets = np.array([2, 1, 0, 1, 4], dtype=np.int32)
        labels = [0, 1, 1, 0] + [0] * 10 + [1, 1]
        scores = [2, 2, 3, 4] + [1] * 12
        values = per_query(sizes, targets, labels, scores)
        expected = 1.5 / (1 + 1 / np.log2(3))
        np.testing.assert_allclose(values[:4], [expected, 0, 0, 0])
        macro = evaluate(sizes, targets, labels, scores)["ndcg10"]
        self.assertAlmostEqual(values[targets > 0].mean(), macro)
        self.assertEqual(per_query([], [], [], []).shape, (0,))

    def test_one_buyer_is_one_cluster_even_when_queries_disagree(self):
        result = compare([-9, -9, -9], [0, 1, 0], [1, 0, 0])
        self.assertEqual(result["ci95_low"], 0)
        self.assertEqual(result["ci95_high"], 0)
        self.assertEqual(result["improved"], 1)
        self.assertEqual(result["worsened"], 1)
        self.assertEqual(result["n_queries"], 3)
        self.assertEqual(result["n_users"], 1)
        json.dumps(result, allow_nan=False)

    def test_paired_bootstrap_matches_explicit_resampling(self):
        users = np.array([5, -12, 4, 5, 5, -12, 5])
        before = np.array([0, 1, 0, 0, 0, 0, 0])
        after = np.array([1, 0, 1, 1, 1, 0, 1])
        result = compare(users, before, after, seed=7, draws=101)
        self.assertAlmostEqual(result["before"], 1 / 7)
        self.assertAlmostEqual(result["after"], 5 / 7)
        self.assertAlmostEqual(result["delta"], 4 / 7)
        sampled = np.random.default_rng(7).choice(np.unique(users), (101, 3))
        means = [
            np.concatenate([(after - before)[users == user] for user in draw]).mean()
            for draw in sampled
        ]
        np.testing.assert_allclose(
            [result["ci95_low"], result["ci95_high"]],
            np.quantile(means, [0.025, 0.975]),
        )
        self.assertEqual(result, compare(users, before, after, seed=7, draws=101))

    def test_invalid_inputs(self):
        for args in (([1], [1], [1], []), ([1], [1], [2], [1]), ([1], [0], [1], [0])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                per_query(*args)
        for args in (([], [], []), ([1], [0], []), ([1], [0], [np.nan])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                compare(*args)
        with self.assertRaises(ValueError):
            compare([1], [0], [1], draws=0)

    def test_reference_allows_pool_change_but_detects_target_change(self):
        meta = np.array([[-2, 1, 0, 1], [1, 4, 1, 1]], dtype=np.int32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "day.npz"
            write_reference(path, meta, [1], [0.8])
            meta[0, 2] += 1
            result = paired_result(path, meta, [1, 1], [0.1, 0.8])
            self.assertEqual(result["delta"], 0.5)
            for col in [0, 1, 3]:
                changed = meta.copy()
                changed[0, col] += 1
                with self.assertRaisesRegex(ValueError, "Reference queries"):
                    paired_result(path, changed, [1, 1], [0.1, 0.8])
