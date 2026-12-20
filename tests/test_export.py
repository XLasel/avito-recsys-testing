"""Крайние случаи пакетной обработки и формирования двух ответов."""

import importlib.util
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import duckdb
import numpy as np

from answers import write_file

LAB = all(importlib.util.find_spec(m) for m in ["implicit", "numba", "torch"])


class OutputTest(unittest.TestCase):
    def test_order_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), duckdb.connect() as db:
            Path("data").mkdir()
            db.execute("""copy (select * from (values ('r_9'),('r_-1')) x(request_id))
             to 'data/requests.parquet' (format parquet)""")
            answer = write_file({"r_-1": "", "r_9": "1 -2"}, "", Path("."))
            self.assertEqual(
                answer.read_bytes(), b"request_id,item_ids\nr_9,1 -2\nr_-1,\n"
            )

    @unittest.skipUnless(LAB, "uv sync --extra lab --frozen")
    def test_intervals(self):
        from export_index import spans

        for small, total in [(True, 31038), (False, 539098)]:
            cursor = 0
            for lo, hi in spans(small):
                self.assertEqual(lo, cursor)
                self.assertGreater(hi, lo)
                cursor = hi
            self.assertEqual(cursor, total)


@unittest.skipUnless(LAB, "uv sync --extra lab --frozen")
class ExportTest(unittest.TestCase):
    def test_signed_keys(self):
        from export_features import keys, split_keys

        q = np.array([0, 0, 1, 1, 7999])
        i = np.array([-(2**31), 2**31 - 1, -(2**31), -1, 42], dtype="i4")
        k = keys(q, i)
        self.assertTrue((np.diff(k) > 0).all())
        a, b = split_keys(k)
        np.testing.assert_array_equal(q, a)
        np.testing.assert_array_equal(i, b)

    def test_top10_and_equal_scores(self):
        from predict import select

        ids = np.arange(-6, 7)
        scores = np.zeros(13)
        scores[10] = 1.0
        self.assertEqual(
            select([0, 11, 2], ids, scores), [[], [4, *range(-6, 3)], [5, 6]]
        )

    def test_als_matches_experiment(self):
        from export_als import best_items
        from latent import top_for_region

        queries = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], "f4")
        ids = np.arange(-130, 110, dtype="i4")
        x = np.ones((len(ids), 2), "f4")
        x[:30, 1] = 0
        blocked = [{-125, 0, -88}, {2, 3}, {-90, 45}]
        got, lengths = best_items(queries, np.zeros(3, int), {0: (ids, x)}, blocked)
        expected = list(top_for_region(np.arange(3), queries, ids, x, blocked))
        self.assertEqual(
            [(q, got[q, j], j + 1) for q in range(3) for j in range(lengths[q])],
            expected,
        )

    def test_transition_null_and_zero(self):
        from export_graph import COLUMNS, votes

        # У соседа есть одна недавняя опора и две альтернативы.
        # Первая просмотрена раньше опоры, вторая спустя 30 минут.
        peers = (
            np.array([0]),
            np.array([0.5]),
            np.array([1]),
            np.array([0.5]),
            np.array([[2000, -1, -1, -1]]),
            np.array([1, 0, 0, 0]),
        )
        basket = tuple(
            np.array(v, dtype="i4")
            for v in [
                [0, 2],
                [2, 3],
                [7, 7],
                [3000, 200],
                [1, 1],
                [1, 1],
                [3000, 200],
                [-1, -1],
                [2, 2],
            ]
        )
        ids, x = votes(7, 1, np.array([], dtype="i4"), peers, basket)
        self.assertEqual(ids.tolist(), [2, 3])
        self.assertTrue(np.isnan(x[0, COLUMNS.index("next20")]))
        self.assertEqual(x[1, COLUMNS.index("next20")], 0)
        self.assertEqual(x[1, COLUMNS.index("next60")], 1)
        self.assertTrue(np.isnan(x[:, COLUMNS.index("msg360")]).all())


@unittest.skipUnless(LAB, "uv sync --extra lab --frozen")
class EnsembleTest(unittest.TestCase):
    def test_cache_depends_on_weights(self):
        from export_index import prediction_folder

        with tempfile.TemporaryDirectory() as name, chdir(name):
            Path("models").mkdir()
            path = Path("models/blend.json")
            path.write_text("first")
            before = prediction_folder()
            path.write_text("second")
            self.assertNotEqual(before, prediction_folder())

    def test_exported_networks(self):
        import pandas as pd
        import torch

        import neural
        from latent import norm
        from predict import Ensemble

        model = Ensemble()
        self.assertEqual(len(model.extra), 5)
        self.assertGreater(model.coef[4], 0)
        # Перед проверяемым запросом есть ещё один. Внутри порции есть пустая группа.
        rg = np.random.default_rng(42)

        def values(*shape):
            return rg.normal(size=shape).astype("f4")

        data = {
            "seq": values(3, 32, 4),
            "seq_vec": values(3, 32, 48),
            "buyer": values(3, 48),
            "anchor": values(3, 48),
            "mask": np.ones((3, 32), bool),
        }
        history = model.intent.models["known"].feature_names_
        stats = {k: np.zeros(3) for k in history[13:] if not k.startswith("cat_")}
        stats["cat"] = np.full(3, model.intent.categories[0])
        data["history"] = pd.DataFrame(stats)
        x = np.abs(values(4, len(model.names)))
        x[:, model.names.index("touches")] = np.nan
        x[:, model.names.index("saves")] = 0
        v = values(4, 48)
        result = model.score(data, 1, np.array([0, 4]), x, v)
        # Все кандидаты незнакомые, поправка для групп равна нулю.
        args = (
            v[None],
            data["seq"][2:],
            data["seq_vec"][2:],
            data["mask"][2:],
            norm(data["buyer"][2:]),
            norm(data["anchor"][2:]),
            np.ones((1, 4), bool),
        )
        with torch.inference_mode():

            def predict(nets, mean, std):
                z = neural.normalize(x, (mean.numpy(), std.numpy()))
                inputs = tuple(torch.from_numpy(a) for a in (z[None], *args))
                return [net(*inputs)[1].numpy()[0] for net in nets]

            old = predict(model.nets, model.mean, model.std)
            extra = predict(model.extra, model.extra_mean, model.extra_std)
        a = model.clf.predict(x, prediction_type="RawFormulaVal")
        b = model.soft.predict(x)
        reference = (
            np.column_stack([a, b, *old, np.mean(extra, axis=0)]) @ model.coef[:5]
        )
        np.testing.assert_allclose(result, reference, atol=5.0e-6, rtol=0)
