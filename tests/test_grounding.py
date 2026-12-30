"""独立核对原图、评分口径、分类统计和示例输出。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluate import aggregate, compare, evaluate, read, save, valid
from upstream.predict import extract_answer, extract_boxes

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PREDICTIONS = ROOT / "examples/predictions.json"


class GroundingTests(unittest.TestCase):
    def test_prompt_and_reference_separation(self):
        tasks = read(DATA / "tasks.json")
        refs = read(DATA / "references.json")
        self.assertEqual(len(tasks), 20)
        self.assertTrue(all(set(t) == {"id", "image", "question", "task"} for t in tasks))
        self.assertEqual(set(refs), {x["id"] for x in tasks})
        self.assertEqual([t["id"] for t in tasks if t["task"] == "vqa"], ["Q01", "Q10"])
        self.assertEqual([tasks[-2], tasks[2]], read(DATA / "demo_tasks.json"))

    def test_coordinates_and_strict_threshold(self):
        # 非正方形图像，横纵坐标分别缩放。IoU = 0.5 不计入 > 0.5。
        r = compare([0, 0, 25, 100], [100, 200], [0, 0, 500, 500], [[500, 0, 1000, 500]])
        self.assertEqual(r["matched"], .5)
        self.assertTrue(r["center_hit"] and not r["gt50"])
        for box in ([1, 3, 4, 3], [-1, 0, 3, 4], [1, 2, 3, 201], [0, 0, float("nan"), 10]):
            self.assertFalse(valid(box, 100, 200))

    def test_average_by_expression_and_failure(self):
        ref = [0, 0, 100, 100]
        other = [200, 200, 300, 300]
        a = compare(ref, [1000, 1000], ref, [other, [0, 0, 50, 100]])
        self.assertEqual(a["within_scene"], .25)
        self.assertEqual(a["best_other"], .5)
        b = compare(None, [1000, 1000], other, [ref])
        self.assertFalse(b["preferred"] or b["center_hit"] or b["has_box"])
        m = aggregate([dict(image="scene1", **a), dict(image="scene2", **b)])
        self.assertEqual((m["matched"], m["within_scene"]), (.5, .125))
        with self.assertRaises(ValueError):
            compare(ref, [1000, 1000], ref, [])

    def test_answer_extraction(self):
        text = "<think>[1,2,3,4]</think> [2,3,5,6]"
        self.assertEqual(extract_boxes(extract_answer(text, False)), [[2, 3, 5, 6]])
        self.assertEqual(extract_answer("[1,2,3,4]", True, True), "")

    def test_mismatch_and_missing_rejected(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for key in ("question", "image_sha256", "answer"):
                predictions = read(PREDICTIONS)
                predictions["results"][0][key] = "other"
                save(root / "bad.json", predictions)
                with self.assertRaises(ValueError):
                    evaluate(DATA, root / "bad.json", root)
            predictions = read(PREDICTIONS)
            predictions["results"].pop()
            save(root / "bad.json", predictions)
            with self.assertRaises(ValueError):
                evaluate(DATA, root / "bad.json", root)

    def test_reference_predictions(self):
        with TemporaryDirectory() as d:
            stats, rows, counts = evaluate(DATA, PREDICTIONS, Path(d))
            self.assertTrue((Path(d) / "by_category.csv").is_file())
        g = stats["grounding"]
        self.assertEqual((g["scenes"], g["n"], g["has_box"], g["preferred"], g["confused"]),
                         (8, 18, 17, 12, 1))
        expected = {
            "车辆": (9, "0.2514", "0.0362", 4, 2), "储罐": (5, "0.5376", "0.0000", 4, 4),
            "棒球场": (2, "0.2926", "0.0000", 1, 0), "公路设施": (2, "0.2447", "0.0045", 1, 0),
            "总体": (18, "0.3348", "0.0186", 10, 6),
        }
        for name, row in {**stats["groups"], "总体": g}.items():
            self.assertEqual((row["n"], f"{row['matched']:.4f}", f"{row['within_scene']:.4f}",
                              row["center_hit"], row["gt50"]), expected[name])
        by_id = {r["id"]: r for r in rows}
        for key, value in {"G01": .4310, "G03": .7631, "G04": .0000, "G05": .6201,
                           "G09": .5625, "G13": .1138}.items():
            self.assertEqual(round(by_id[key]["matched"], 4), value)
        self.assertEqual(round(by_id["G13"]["best_other"], 4), .3262)
        self.assertEqual([(r["answer"], r["correct"]) for r in counts], [("2", True), ("4", True)])


if __name__ == "__main__":
    unittest.main()
