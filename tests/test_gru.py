"""Проверки ансамбля на миниатюрных данных без обучения на всей истории."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

LAB = all(importlib.util.find_spec(m) for m in ["implicit", "torch"])


@unittest.skipUnless(LAB, "uv sync --extra lab --frozen")
class GRUTest(unittest.TestCase):
    def setUp(self):
        import torch

        import gru
        import neural

        self.names = neural.BUYER + neural.ITEM + ["touches"]
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.directory = Path(self.folder.name)
        self.originals = []
        for seed in gru.SEEDS:
            model = gru._network(self.names, seed).eval()
            self.originals.append(model)
            state = {
                "days": [1, 2, 3, 4],
                "seed": seed,
                "names": self.names,
                "weights": gru._message_weights(model),
                "mean": torch.zeros(len(self.names)),
                "std": torch.ones(len(self.names)),
            }
            torch.save(state, self.directory / f"gru{seed}.pt")

    def test_saved_message_scores(self):
        import torch

        import gru

        nets, _, _ = gru.load(self.directory, self.names)
        self.assertEqual(len(nets), 5)
        inputs = (
            torch.randn(2, 3, 2 * len(self.names)),
            torch.randn(2, 3, 48),
            torch.randn(2, 8, 4),
            torch.randn(2, 8, 48),
            torch.ones((2, 8), dtype=torch.bool),
            torch.randn(2, 48),
            torch.randn(2, 48),
            torch.tensor([[True, True, True], [True, False, False]]),
        )
        with torch.inference_mode():
            for full, net in zip(self.originals, nets, strict=True):
                expected = full(*inputs)[1][:, :, 0]
                torch.testing.assert_close(net(*inputs)[1], expected)
        self.assertFalse(
            torch.equal(nets[0].rnn.weight_ih_l0, nets[1].rnn.weight_ih_l0)
        )

    def test_training_days_before_prediction(self):
        import gru

        with self.assertRaises(ValueError):
            gru.load(self.directory, self.names, day=1)

    def test_rejects_mixed_normalization(self):
        import torch

        import gru

        path = self.directory / f"gru{gru.SEEDS[-1]}.pt"
        state = torch.load(path, weights_only=True)
        state["mean"][0] += 1
        torch.save(state, path)
        with self.assertRaises(ValueError):
            gru.load(self.directory, self.names)
