"""验证两阶段的评分公式、同图重构与 EasyR1 接口。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from grpo import CONFIG, clipped_term, group_advantages, reconstruct, run
from upstream.reward import compute_score, grounding_score, iou, vqa_score
from upstream.rl import build_command, convert

DATA = Path(__file__).resolve().parents[1] / "data"


def source(filename):
    return json.loads((DATA / "grpo" / filename).read_text(encoding="utf-8"))


class GrpoTests(unittest.TestCase):
    def test_worked_examples(self):
        with TemporaryDirectory() as folder:
            result = run(DATA, Path(folder))
            saved = json.loads((Path(folder) / "grpo.json").read_text(encoding="utf-8"))
            self.assertEqual(result, saved)
            self.assertEqual(result["grounding"]["iou"], 0.6)
            self.assertEqual(result["grounding"]["reward"], 0.64)
            self.assertEqual(result["vqa"]["accuracy"], 0.75)
            self.assertEqual(result["vqa"]["reward"], 0.775)
            for key in ("grounding", "vqa"):
                row = result[key]
                self.assertEqual(len(row["rewards"]), 4)
                self.assertAlmostEqual(sum(row["advantages"]), 0.0)
                self.assertAlmostEqual(row["regularized_objective"],
                                       row["clipped_objective"] - 0.01 * row["mean_kl"])

    def test_reconstruction(self):
        scene = source("same_image.json")
        record = reconstruct(**scene, seed=42)
        self.assertEqual(len(record["options"]), 12)
        self.assertGreaterEqual(12 - len(record["labels"]), 2)
        self.assertGreaterEqual(len(record["labels"]), 1)
        for (letter, pair), raw in zip(record["options"].items(), scene["pairs"], strict=True):
            self.assertIn(raw["question"], pair)
            self.assertEqual(pair.split("| A: ")[1] == raw["answer"], letter in record["labels"])
        with self.assertRaises(ValueError):
            reconstruct(scene["image"], scene["pairs"][:10], seed=42)
        with self.assertRaises(ValueError):
            reconstruct(**scene, seed=42, n_wrong=1)
        scene["pairs"][1]["image"] = "other.jpg"
        with self.assertRaises(ValueError):
            reconstruct(**scene, seed=42)

    def test_policy_terms(self):
        self.assertEqual(group_advantages([1, 1, 1, 1]), [0] * 4)
        self.assertAlmostEqual(group_advantages([0, 1, 2])[2], 1 / (1 + 1e-6))
        self.assertEqual(clipped_term(1.5, 1, 0.2), 1.2)
        self.assertEqual(clipped_term(0.4, -1, 0.2), -0.8)
        self.assertEqual(clipped_term(0.4, 1, 0.2), 0.4)
        self.assertEqual(clipped_term(1.5, -1, 0.2), -1.5)

    def test_format_and_answer(self):
        bbox = [0, 0, 15, 10]
        self.assertEqual(iou(bbox, [5, 0, 20, 10]), 0.5)
        self.assertEqual(grounding_score("<think>[0,0,15,10]</think>", bbox)["overall"], 0.05)
        self.assertEqual(grounding_score("[0,0,15,10]", bbox)["overall"], 0)
        for answer, accuracy in [("A B A", 1), ("A", 0.75), ("A, B, Z", 0), ("", 0.5)]:
            score = vqa_score("<think>C</think>\n" + answer, "ABCD", "AB")
            self.assertEqual(score["accuracy"], accuracy)
        prefixed = [{"ground_truth": {"bbox": bbox}, "response": "…</think>\n[0,0,15,10]"}]
        self.assertEqual(compute_score(prefixed, think_in_prompt=True)[0]["overall"], 1.0)

    def test_training_interfaces(self):
        bridge = convert(source("overpass.json"), "grounding", DATA / "demo/images")
        self.assertEqual(bridge["answer"], {"bbox": [790, 790, 870, 840]})
        # 验证问答转换器的数据结构，测试夹具只检查文件存在，不参与图像推理。
        with TemporaryDirectory() as folder:
            out = Path(folder)
            row = source("same_image.json")
            (out / row["image"]).touch()
            record = convert(row, "vqa", out, seed=42)
            self.assertEqual(record["problem"].count("<image>"), 1)
            self.assertEqual(len(record["answer"]["options"]), 12)
            args = SimpleNamespace(stage="vqa", tp=4, gpus=8, model=out, batch=CONFIG["batch"],
                                   think_in_prompt=True)
            command = build_command(args, out)
            for setting in ["trainer.total_epochs=2", "algorithm.kl_coef=0.01",
                            "worker.rollout.n=4", "worker.actor.optim.lr=1.0e-06",
                            "worker.reward.reward_function_kwargs.think_in_prompt=true"]:
                self.assertIn(setting, command)


if __name__ == "__main__":
    unittest.main()
