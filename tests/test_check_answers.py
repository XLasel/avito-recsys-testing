import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import duckdb

from recsys.inference.checks import check_answers
from recsys.inference.export import assemble


class CheckAnswersTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tables = {
            "catalog": """SELECT * FROM (VALUES
                (1, 1, 1), (-2, 1, 1), (3, 1, 1), (4, 1, 1),
                (5, 1, 2), (6, 2, 1), (7, 3, 3), (8, 1, NULL)
            ) t(item_id, microcat_id, region_id)""",
            "history": """SELECT * FROM (VALUES
                (10, 1, 'first_text_message'), (10, -2, 'view'),
                (10, 3, 'favorite'), (10, 4, 'first_text_message')
            ) t(user_id, item_id, event_type)""",
            "requests_extra": """SELECT * FROM (VALUES
                ('a', 10, 1), ('b', 11, 1), ('c', 12, 7)
            ) t(request_id, user_id, anchor_item_id)""",
            "requests": "SELECT * FROM requests_extra WHERE request_id = 'a'",
        }
        with duckdb.connect() as db:
            for name, sql in tables.items():
                db.execute(f"CREATE TABLE {name} AS {sql}")
                db.execute(
                    f"COPY {name} TO ? (FORMAT PARQUET)",
                    [str(self.root / f"{name}.parquet")],
                )

    def write(self, stepik="a,3 -2", extra="c,\nb,-2 3 4\na,3 -2"):
        for name, text in (("answer", stepik), ("answer_extra", extra)):
            (self.root / f"{name}.csv").write_text(
                f"request_id,item_ids\n{text}\n", encoding="utf-8"
            )

    def test_allowed_seen_items_and_empty_group(self):
        self.write()
        stats = check_answers(self.root, self.root)
        self.assertEqual(stats["answer.csv"], {2: 1})
        self.assertEqual(stats["answer_extra.csv"], {0: 1, 2: 1, 3: 1})

    def test_bad_rows(self):
        examples = {
            "a,3 -2\na,3 -2": "повторный",
            "x,3 -2": "лишний",
            "a,3 3": "разных",
            "a,3.0": "целых",
            "a,1 2 3 4 5 6 7 8 9 10 11": "до 10",
            "a,3 -2,": "два поля",
            "a,3 -2\n": "два поля",
        }
        for row, reason in examples.items():
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, reason):
                self.write(stepik=row)
                check_answers(self.root, self.root)

    def test_missing_extra_row_or_changed_order(self):
        for extra in ("b,-2 3 4\na,3 -2", "c,\nb,-2 3 4\na,-2 3"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.write(extra=extra)
                check_answers(self.root, self.root)

    def test_forbidden_items(self):
        for item in (1, 4, 5, 6, 8, 999):
            with (
                self.subTest(item=item),
                self.assertRaisesRegex(ValueError, "Недопустимая"),
            ):
                self.write(stepik=f"a,{item}", extra=f"c,\nb,-2 3 4\na,{item}")
                check_answers(self.root, self.root)

    def test_short_when_more_candidates_exist(self):
        self.write(extra="c,\nb,4\na,3 -2")
        with self.assertRaisesRegex(ValueError, "дополнить"):
            check_answers(self.root, self.root)
        check_answers(self.root, self.root, allow_short=True)

    def export_fixture(self, rows):
        data = self.root / "data"
        data.mkdir()
        for path in self.root.glob("*.parquet"):
            path.rename(data / path.name)
        predictions = self.root / "work/export/predictions"
        predictions.mkdir(parents=True)
        (predictions / "0.csv").write_text(rows, encoding="utf-8")

    def test_inference_writes_separate_files_in_request_order(self):
        self.export_fixture("c,\nb,-2 3 4\na,3 -2\n")
        with (
            chdir(self.root),
            patch("recsys.inference.index.spans", return_value=[(0, 3)]),
        ):
            output = Path("work/predictions")
            assemble(Path("."), small=False, output_dir=output)
            self.assertFalse(Path("answer.csv").exists())
            self.assertFalse(Path("answer_extra.csv").exists())
            self.assertEqual(
                (output / "answer_extra.csv").read_bytes(),
                b"request_id,item_ids\na,3 -2\nb,-2 3 4\nc,\n",
            )
            self.assertEqual(
                (output / "answer.csv").read_bytes(), b"request_id,item_ids\na,3 -2\n"
            )

    def test_verify_detects_different_extra_file_without_overwrite(self):
        self.export_fixture("c,\nb,-2 3 4\na,3 -2\n")
        self.write(extra="a,3 -2\nb,3 -2 4\nc,")
        path = self.root / "answer_extra.csv"
        before = path.read_bytes()
        with (
            chdir(self.root),
            patch("recsys.inference.index.spans", return_value=[(0, 3)]),
            self.assertRaisesRegex(ValueError, "answer_extra.csv"),
        ):
            assemble(Path("."), small=False)
        self.assertEqual(path.read_bytes(), before)

    def test_invalid_predictions_preserve_existing_output(self):
        self.export_fixture("c,\nb,-2 3 4\na,1 -2\n")
        self.write()
        before = {p: p.read_bytes() for p in self.root.glob("*.csv")}
        with (
            chdir(self.root),
            patch("recsys.inference.index.spans", return_value=[(0, 3)]),
            self.assertRaisesRegex(ValueError, "Недопустимая"),
        ):
            assemble(Path("."), small=False, output_dir=Path("."))
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)
