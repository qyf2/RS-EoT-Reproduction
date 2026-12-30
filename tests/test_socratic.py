"""苏格拉底式问答、样本与监督目标的可离线执行的测试。"""
import math
from pathlib import Path
import tempfile
import unittest

from socratic import ROOT, load, masked_cross_entropy, merge, replay, synthesize, validate_record
from upstream.sft import prepare


DEMO = ROOT / "data/demo"


class TestSocratic(unittest.TestCase):
    def test_accepted_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples, audit = replay(DEMO, Path(tmp))
            self.assertEqual((len(audit), len(samples)), (10, 5))
            road = next(s for s in samples if s["images"][0].endswith("03527_0000.png"))
            self.assertEqual(validate_record(road), "a dirt road")
            response = road["messages"][1]["content"]
            self.assertLess(response.index("dominant land cover"), response.index("prominent linear feature"))
            self.assertNotIn("V_decision", response)

    def test_verifier_filters_and_merge_avoids_cached_text(self):
        row = next(r for r in load(DEMO / "trajectories.json") if r["loop_result"]["success"])
        loop = row["loop_result"]
        loop["self_talk_merged"] = "sentinel"
        examples, _ = synthesize([row], DEMO / "images", "data/demo/images")
        self.assertNotIn("sentinel", examples[0]["messages"][1]["content"])
        loop["chat_history"][-1]["V_decision"] = "REJECT"
        self.assertEqual(synthesize([row], DEMO / "images", "data/demo/images")[0], [])

    def test_invalid_rounds(self):
        with self.assertRaises(ValueError):
            merge([{}] * 7, "2")
        with self.assertRaises(ValueError):
            merge([{"round": 1, "R_response": "<thinking>Count</thinking><question>How many?</question>"},
                   {"round": 2, "R_response": "<thinking>Two</thinking>[Final Answer]: 2"}], "2")

    def test_masked_cross_entropy(self):
        expected = -(math.log(.75) + math.log(.5)) / 2
        self.assertAlmostEqual(masked_cross_entropy([0, .75, .5, 0], [0, 1, 1, 0]), expected)
        with self.assertRaises(ValueError):
            masked_cross_entropy([.4], [0])
        with self.assertRaises(ValueError):
            masked_cross_entropy([.4, .3], [1])

    def test_sft_template_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            replay(DEMO, work)
            n = prepare(work / "accepted.json", work / "sft")
            self.assertEqual(n, 5)
            cfg = load(work / "sft/train.json")
            self.assertEqual(cfg["template"], "qwen2_vl_thinking")
            self.assertEqual(cfg["finetuning_type"], "full")
            self.assertEqual((cfg["num_train_epochs"], cfg["learning_rate"]), (5, 3e-5))
            for sample in load(work / "sft/samples.json"):
                self.assertTrue(Path(sample["images"][0]).is_file())
                self.assertTrue(validate_record(sample))
            with self.assertRaises(FileExistsError):
                prepare(work / "accepted.json", work / "sft")


if __name__ == "__main__":
    unittest.main()
