"""Проверка среза на маленьком каталоге без доступа к исходным данным."""

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import duckdb
import numpy as np

from recsys.research.baseline import run
from recsys.research.baseline_features import collect
from recsys.retrieval.candidates import DAY

CUT = -DAY


class CandidateTest(unittest.TestCase):
    def day(self, future):
        # 90 отсутствует в каталоге. Через него покупатель 10 связан с покупателем 20.
        past = [
            (10, 3, -300, "first_text_message"),
            (10, 90, -200, "view"),
            (10, 2, -95, "favorite"),
            (10, 1, -60, "view"),
            (20, 90, -190, "view"),
            (20, 4, -180, "view"),
            (20, 5, -170, "view"),
            (20, 3, -160, "view"),
            (30, 8, -21600, "view"),
        ]
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), duckdb.connect() as db:
            Path("data").mkdir()
            db.execute("""
                COPY (SELECT i::int AS item_id,1 AS microcat_id,1 AS location_id,
                       IF(i=5,2,1) AS region_id FROM range(1,9) t(i))
                TO 'data/catalog.parquet' (FORMAT PARQUET)
            """)
            db.execute("CREATE TABLE raw_fixture(u int,i int,dt int,kind varchar)")
            db.executemany("INSERT INTO raw_fixture VALUES (?,?,?,?)", past + future)
            db.execute(f"""
                COPY (SELECT u AS user_id,i AS item_id,kind AS event_type,
                    (dt+{CUT})::bigint*1000000 AS event_time_offset_us,
                    1 AS microcat_id, IF(i=5,2,1) AS region_id FROM raw_fixture)
                    TO 'data/history.parquet' (FORMAT PARQUET)
            """)
            return collect(db, 1)

    def test_graph_eligibility_and_future(self):
        future = [(10, i, 0, "first_text_message") for i in [1, 3, 4, 5]]
        future += [(10, 2, DAY, "first_text_message"), (30, 7, 5, "first_text_message")]
        a = self.day(future)
        b = self.day(
            future + [(20, 2, 1, "favorite"), (10, 2, 5, "first_text_message")]
        )
        np.testing.assert_array_equal(a["meta"], [[10, 1, 2, 1], [30, 8, 0, 1]])
        np.testing.assert_array_equal(a["ids"], [2, 4])
        np.testing.assert_array_equal(a["y"], [0, 1])
        np.testing.assert_array_equal(b["y"], [1, 1])
        np.testing.assert_array_equal(a["x"], b["x"])
        self.assertGreater(a["x"][1, list(a["names"]).index("archive_score")], 0)
        self.assertFalse({"qid", "item_id", "label", "goals"}.intersection(a["names"]))

    def test_invalid_time_direction(self):
        for train_day, eval_day in [(1, 2), (1, 1), (3, 0)]:
            with self.assertRaises(ValueError):
                run(train_day, eval_day, False)
