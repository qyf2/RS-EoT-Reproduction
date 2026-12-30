"""检查原文表 1、表 4 和两种问答对照的文献差值。"""

import json
from pathlib import Path
import tempfile
import unittest

import benchmarks


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.tables = benchmarks.run(benchmarks.ROOT / "data", self.out)

    def test_published_main_table(self):
        saved = json.loads((self.out / "literature.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, self.tables)
        self.assertIn("2511.22396v2", saved["url"])
        self.assertEqual(
            {item["dataset"]: item["delta_pp"] for item in saved["benchmarks"]},
            {"RSFG-VQA": 5.40, "VRSBench-VQA": 0.64, "RSVQA": 7.96,
             "DIOR-RSVG": 9.65, "VRSBench-Ref": 26.05},
        )

    def test_adjacent_stage_changes(self):
        base, sft, loc, qa = self.tables["stages"]
        self.assertEqual(base["delta_pp"], {})
        self.assertEqual(sft["delta_pp"]["Pass@5"], 14.01)
        self.assertEqual(sft["delta_pp"]["mIoU"], -21.69)
        self.assertEqual(loc["delta_pp"]["mIoU"], 31.62)
        self.assertEqual(qa["delta_pp"]["mIoU"], -0.05)
        self.assertEqual(qa["delta_pp"]["Avg@5"], 5.65)
        self.assertEqual(qa["mIoU"], 45.52)

    def test_qa_comparisons(self):
        self.assertEqual(self.tables["synthesis"]["delta_pp"],
                         {"Avg@5": -1.43, "Conv@5": 0.77, "Pass@5": 7.90})
        self.assertEqual(self.tables["reconstruction"]["delta_pp"],
                         {"Avg@5": 0.43, "Conv@5": 1.43, "Pass@5": 1.60})

    def test_invalid_percentages(self):
        for value in (False, float("nan"), -1, 101):
            with self.assertRaises(ValueError):
                benchmarks.difference(value, 0)
