import unittest

import numpy as np

from recsys.ranking.blend import blend


class BlendTest(unittest.TestCase):
    def test_group_boundaries_and_weights(self):
        a = np.array([10000.0, -10000.0, 3.0])
        b = -a
        c = np.zeros(3)
        score = blend(a, b, c, c, [2, 0, 1])
        np.testing.assert_allclose(score, [0.46, 0.54, 1.0])

    def test_empty_batch(self):
        x = np.empty(0)
        self.assertEqual(blend(x, x, x, x, [0, 0]).size, 0)

    def test_mismatched_sizes(self):
        x = np.ones(2)
        with self.assertRaises(ValueError):
            blend(x, x, x, x, [1])
