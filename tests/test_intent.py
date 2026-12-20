"""Как меняются оценки незнакомых карточек, просмотренных и избранных."""

import importlib.util
import unittest
from unittest.mock import Mock

import duckdb
import numpy as np

LAB = all(importlib.util.find_spec(m) for m in ["implicit", "pandas"])
if LAB:
    import pandas as pd

    from intent import FIELDS, Intent, profile


@unittest.skipUnless(LAB, "uv sync --extra lab --frozen")
class IntentTest(unittest.TestCase):
    def test_history(self):
        with duckdb.connect() as db:
            db.execute(
                "create table focus as select * from (values (1, 21), (0, 20)) q(qid, cat)"
            )
            db.execute("""create table mine as select * from (values
                (0, 8, 1, 2400, true, true, 600),
                (0, 8, 3,  300, true, true, 400),
                (0, 8, 2,  100, true, true, 200),
                (0, 8, 1,  300, true, true, 0)
                ) t(qid,i,kind,age,same_cat,is_anchor,before_gap)""")
            result = profile(db)
            pd.testing.assert_frame_equal(result, profile(db))
        self.assertEqual(result.cat.tolist(), [20, 21])
        self.assertTrue(pd.isna(result.loc[1, "contacts"]))
        # Просмотр одновременно с сообщением и сохранение позже него не учитываются.
        self.assertEqual(result.loc[0, "any_save_all"], 0)
        self.assertEqual(result.loc[0, "med_last_lag_all"], 2100)
        self.assertEqual(result.loc[0, "multi_all"], 0)

    def test_offset(self):
        model = Intent.__new__(Intent)
        model.categories = [3]
        model.models = {k: Mock() for k in ("known", "favorite")}
        model.models["known"].predict.return_value = 2 * np.log(3)
        model.models["favorite"].predict.return_value = 2 * np.log(2)
        names = [*FIELDS, "touches", "saves"]
        x = np.zeros((5, len(names)))
        x[:, -2:] = [[np.nan, 0], [1, 1], [1, 0], [np.nan, 0], [np.nan, 0]]
        history = pd.DataFrame({"cat": [3, 4, 3, 3]}, index=range(5, 9))
        # Первая и последняя группы пусты. В третьей всего одна карточка.
        delta = model.offset(history, [0, 4, 1, 0], x, names, np.zeros(5))
        np.testing.assert_allclose(np.exp(delta), [0.5, 2.0, 1.0, 0.5, 1.0])
        self.assertEqual(len(history.columns), 1)
        self.assertEqual(
            len(model.offset(history, [0] * 4, x[:0], names, np.zeros(0))), 0
        )

    def test_mismatch(self):
        model = Intent.__new__(Intent)
        with self.assertRaises(ValueError):
            model.offset(
                pd.DataFrame({"cat": [0]}), [1], np.empty((0, 2)), [], np.zeros(0)
            )


if __name__ == "__main__":
    unittest.main()
