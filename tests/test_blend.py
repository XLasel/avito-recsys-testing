"""Весовые коэффициенты и порядок обучения."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

LAB = all(importlib.util.find_spec(m) for m in ["implicit", "numba", "torch", "scipy"])


@unittest.skipUnless(LAB, "uv sync --extra lab --frozen")
class BlendTest(unittest.TestCase):
    def setUp(self):
        import blend

        self.x = np.random.default_rng(16).normal(size=(6, 6))
        self.samples = [
            blend.example(
                self.x, np.array([3, 3]), np.array([2, 1]), np.array([0, 1, 1, 0, 0, 0])
            )
        ]

    def test_derivative(self):
        import blend

        coef = np.array([0.1, 0.3, 0.2, 0.2, 0.4, 1.1])
        _, g = blend.objective(coef, self.samples)

        def value(t):
            return blend.objective(t, self.samples)[0]

        diff = [(value(coef + e) - value(coef - e)) / 2e-6 for e in 1e-6 * np.eye(6)]
        np.testing.assert_allclose(diff, g, atol=1.0e-7)

    def test_constant_per_query(self):
        import blend

        w = blend.fit(self.samples)
        x = self.x.copy()
        x[:3] += 12
        x[3:] = 0
        alt = blend.example(
            x, np.array([3, 3]), np.array([2, 1]), np.array([0, 1, 1, 0, 0, 0])
        )
        np.testing.assert_allclose(w, blend.fit([alt]), atol=1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            blend.save(Path(tmp), [2, 1], w)
            np.testing.assert_array_equal(blend.load(tmp), w)

    def test_days(self):
        from train_final import BLEND_DAYS, INTENT_DAYS

        for model in [INTENT_DAYS, BLEND_DAYS]:
            for test, train in model.items():
                self.assertGreater(min(train), test)
        self.assertEqual(BLEND_DAYS[0], [2, 1])
