"""Проверка установленного CLI вне репозитория, без данных и весов."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CliTest(unittest.TestCase):
    def cli(self, *args):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-m", "recsys", *args],
                check=False,
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertFalse((Path(tmp) / "work").exists())
            return result

    def test_help_without_data(self):
        result = self.cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("check", "verify", "infer", "validate", "train"):
            self.assertIn(command, result.stdout)
        for command, option in [
            ("check", "--output-dir"),
            ("verify", "--full"),
            ("infer", "--output-dir"),
            ("validate", "--day"),
        ]:
            with self.subTest(command=command):
                result = self.cli(command, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(option, result.stdout)

    def test_invalid_arguments(self):
        for args, error in [
            (("validate", "--day", "0"), "--day"),
            (("validate", "--day", "12"), "--day"),
            (("unknown",), "unknown"),
        ]:
            with self.subTest(args=args):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(error, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_check_without_data(self):
        result = self.cli("check")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)
