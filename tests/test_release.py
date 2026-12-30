"""验证干净副本首次运行的行为和报告。"""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run
from socratic import load, training_dir


class ReleaseTests(unittest.TestCase):
    def test_partial_data_not_silently_ignored(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(training_dir(root), root / "sample_sft")
            (root / "training").mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "数据不完整"):
                training_dir(root)
            (root / "training/images").mkdir()
            (root / "training/messages.json").touch()
            self.assertEqual(training_dir(root), root / "training")

    def test_report_from_tracked_predictions(self):
        original = run.EXAMPLES / "predictions.json"
        before = original.read_bytes()
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            run.pipeline(out, original)
            info = load(out / "summary.json")
            mode = info["socratic"]["sft_mode"]
            self.assertEqual(info["socratic"]["sft_records"], {"sample": 1, "full": 4333}[mode])
            report = (out / "index.html").read_text(encoding="utf8")
            self.assertIn("内置示例" if mode == "sample" else "完整数据", report)
            self.assertIn("0.3348", report)
            self.assertIn("0.0186", report)
            self.assertEqual(report.count('<img src="data:image/'), 9)
            self.assertTrue((out / "by_category.csv").is_file())
            self.assertEqual(load(out / "evaluation.json")["counting"]["correct"], 2)
        self.assertEqual(original.read_bytes(), before)
