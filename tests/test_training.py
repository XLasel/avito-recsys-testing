"""Проверки расширенного пайплайна на маленьких данных без сетевых вызовов."""

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import duckdb
import numpy as np

from recsys.retrieval.candidates import DAY, prepare_queries


class LabTest(unittest.TestCase):
    def test_graph_and_features_use_only_prefix(self):
        from recsys.ranking.features import collect_pool, matrix
        from recsys.retrieval.factors import ROOT
        from recsys.retrieval.graph import graph, history
        from recsys.retrieval.latent import retrieve

        def collect(more):
            with (
                tempfile.TemporaryDirectory() as tmp,
                chdir(tmp),
                duckdb.connect() as db,
            ):
                Path("data").mkdir()
                path = ROOT / "day1"
                path.mkdir(exist_ok=True, parents=True)
                db.execute("""
                    copy (select i::int item_id,1 microcat_id,1 location_id,
                          if(i=5,2,1) region_id from range(1,9) t(i))
                    to 'data/catalog.parquet' (format parquet)
                """)
                db.execute("create table log_fixture(u int,i int,dt int,kind varchar)")
                events = [
                    (10, 3, -300, "first_text_message"),
                    (10, 90, -200, "view"),
                    (10, 2, -95, "favorite"),
                    (10, 1, -60, "view"),
                    (20, 90, -190, "view"),
                    (20, 4, -185, "view"),
                    (20, 4, -178, "view"),
                    (20, 4, -170, "first_text_message"),
                    (20, 5, -168, "view"),
                    (20, 3, -160, "view"),
                    (10, 4, 0, "first_text_message"),
                ]
                db.executemany(
                    "insert into log_fixture values (?,?,?,?)", events + more
                )
                db.execute(f"""
                    copy (select u user_id,i item_id,kind event_type,(dt-{DAY})::bigint*1000000
                          event_time_offset_us,1 microcat_id, if(i=5,2,1) region_id
                          from log_fixture) to 'data/history.parquet' (format parquet)
                """)
                prepare_queries(db, 1)
                history(db, -DAY)
                graph(db, -DAY)
                for table in ["graph", "personal", "mine", "focus", "truth"]:
                    db.execute(
                        f"copy {table} to '{path}/{table}.parquet' (format parquet)"
                    )
                retrieve(db, 1)
                with duckdb.connect() as other:
                    collect_pool(other, 1)
                    return matrix(other)

        a = collect([])
        b = collect([(20, 2, 1, "favorite"), (10, 2, 5, "first_text_message")])
        meta, ids, y, x, names = a
        np.testing.assert_array_equal(meta, [[10, 1, 2, 1]])
        np.testing.assert_array_equal(ids, [2, 4])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(b[2], [1, 1])
        np.testing.assert_array_equal(x, b[3])
        self.assertEqual(x[1, names.index("peers")], 1)
        self.assertEqual(x[1, names.index("next20")], 1)
        self.assertEqual(x[1, names.index("msg20")], 1)
        self.assertFalse(
            {"goals", "label", "qid", "i", "u", "cat", "reg", "loc"}.intersection(names)
        )

    def test_retrieval(self):
        from recsys.retrieval.latent import lookup, top_for_region

        ids = np.array([3, 5, 7, 9])
        v = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
        np.testing.assert_array_equal(
            lookup(ids, v, [3, 4, 10]), [[1, 0], [0, 0], [0, 0]]
        )
        seen = [{3}, set()]
        got = list(
            top_for_region(
                np.array([0, 1]), np.array([[1, 0], [0, 0]]), ids, v, seen, limit=1
            )
        )
        self.assertEqual(got, [(0, 7, 1)])

    def test_training_keeps_all_goals(self):
        from recsys.ranking.neural import training_rows

        rows = training_rows(
            np.array([0, 5, 3]),
            np.array([1, 1, 0, 0, 0, 0, 0, 0]),
            np.random.default_rng(42),
            1,
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue({0, 1}.issubset(rows))
        self.assertLess(max(rows), 5)

    def test_rotation_and_padding(self):
        import torch

        from recsys.ranking.neural import BUYER, ITEM, Choice, loss

        torch.manual_seed(7)
        names = BUYER + ITEM + ["touches"]
        x = torch.randn(2, 3, 2 * len(names))
        x[:, :, : len(BUYER)] = x[:, 0:1, : len(BUYER)].clone()
        valid = torch.tensor([[True, True, False], [True, True, True]])
        v = torch.randn(2, 3, 48)
        seq = torch.randn(2, 32, 4)
        events = torch.randn(2, 32, 48)
        mask = torch.ones(2, 32, dtype=torch.bool)
        mask[0] = False
        user, anchor = torch.randn(2, 2, 48)
        for gru in (True, False):
            model = Choice(names, gru).eval()
            a = model(x, v, seq, events, mask, user, anchor, valid)
            z = x.clone()
            z[0, 2] = 100
            b = model(z, -v, seq, -events, mask, -user, -anchor, valid)
            for s, t in zip(a, b):
                torch.testing.assert_close(s[valid], t[valid])
            y = torch.tensor([[0, 1, 0], [1, 0, 0]])
            w = torch.ones(2)
            self.assertTrue(torch.isfinite(loss(a[1], y, valid, w)))

    def test_time_order_and_group_keys(self):
        from recsys.ranking.trees import folder
        from recsys.research.compare import paired

        with self.assertRaises(ValueError):
            folder([1, 3], 2)
        with self.assertRaises(ValueError):
            paired(np.array([[10, 1, 0, 1]]), [], [], np.array([[10, 2, 0, 1]]), [], [])
