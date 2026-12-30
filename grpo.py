"""同图问答重构与两阶段 GRPO 算例。真实训练入口见 upstream/rl.py。"""
import json
import math
import random
import statistics
import string
from pathlib import Path

from upstream.reward import compute_score

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs/grpo.json").read_text(encoding="utf-8"))


def reconstruct(image, pairs, *, seed, n_wrong=None):
    """将同一影像的 11 至 14 个原始是非或计数问答重构为多选题。"""
    k = len(pairs)
    if not 10 < k < 15:
        raise ValueError("同图重构需要 11 至 14 个问答对。")
    rng = random.Random(seed)
    if n_wrong is None:
        n_wrong = rng.randint(2, k - 1)
    if not 1 < n_wrong < k:
        raise ValueError("干扰项数应大于 1 且小于总选项数。")
    wrong = set(rng.sample(range(k), n_wrong))
    options, labels = {}, []
    for index, item in enumerate(pairs):
        if item.get("image", image) != image:
            raise ValueError("问答对来自不同影像。")
        question = item["question"].strip()
        answer = str(item["answer"]).strip().lower()
        if not question or (answer not in ("yes", "no") and not answer.isdecimal()):
            raise ValueError("仅支持非空问题以及 yes、no 或非负整数答案。")
        letter = string.ascii_uppercase[index]
        if index not in wrong:
            labels.append(letter)
        elif answer in ("yes", "no"):
            answer = "no" if answer == "yes" else "yes"
        else:
            count = int(answer)
            delta = rng.randint(1, 3)
            answer = str(count + rng.choice([-delta, delta] if count >= delta else [delta]))
        options[letter] = f"Q: {question} | A: {answer}"
    lines = ["Which of the following QA pairs match this remote sensing image?"]
    lines.extend(f"{letter}. {text}" for letter, text in options.items())
    return {"image": image, "problem": "\n".join(lines), "options": options, "labels": labels}


def group_advantages(rewards, eps=1e-6):
    """同一问题内归一化，采用与 EasyR1 torch.std 一致的样本标准差。"""
    if len(rewards) < 2 or eps <= 0:
        raise ValueError("组内至少需要两个分数，稳定项应为正。")
    avg, sigma = statistics.mean(rewards), statistics.stdev(rewards)
    return [(reward - avg) / (sigma + eps) for reward in rewards]


def clipped_term(ratio, advantage, delta):
    """单个有效词元的裁剪目标。"""
    if not math.isfinite(ratio) or ratio <= 0 or not 0 < delta < 1:
        raise ValueError("概率比和裁剪区间无效。")
    clipped = min(1 + delta, max(1 - delta, ratio))
    return min(ratio * advantage, clipped * advantage)


def score_group(stage, target, example):
    """每条候选取一个示例词元，演算组内优势、裁剪目标和 KL 惩罚。"""
    responses = example[stage]
    if len(responses) != CONFIG["rollouts"]:
        raise ValueError("候选数与配置不符。")
    scores = compute_score([
        {"ground_truth": target, "response": f"<think>…</think>\n{answer}"}
        for answer in responses
    ])
    rewards = [score["overall"] for score in scores]
    advantages = group_advantages(rewards)
    terms, kl = [], []
    for adv, old, new, ref in zip(advantages, example["old_prob"], example["new_prob"],
                                  example["reference_prob"], strict=True):
        if not all(0 < p <= 1 for p in (old, new, ref)):
            raise ValueError("样例词元概率须在 (0, 1] 内。")
        terms.append(clipped_term(new / old, adv, CONFIG["clip_delta"]))
        # EasyR1 的 low_var_kl 估计，u = log p_ref - log p_new。
        u = max(-20, min(20, math.log(ref / new)))
        kl.append(min(10, math.expm1(u) - u))
    avg_term, avg_kl = statistics.mean(terms), statistics.mean(kl)
    return {
        "reward": rewards[0], "accuracy": scores[0]["accuracy"], "format": scores[0]["format"],
        "candidates": responses, "rewards": rewards, "advantages": advantages,
        "clipped_terms": terms, "clipped_objective": avg_term, "mean_kl": avg_kl,
        "regularized_objective": avg_term - CONFIG["kl_coef"] * avg_kl,
    }


def run(data: Path, out: Path) -> dict:
    """离线计算奖励与目标，无需模型权重或训练服务器。"""
    def read(name):
        return json.loads((data / "grpo" / name).read_text(encoding="utf-8"))

    bridge, roads = read("overpass.json"), read("roads.json")
    example, scene = read("worked_examples.json"), read("same_image.json")
    grounding = score_group("grounding", {"bbox": bridge["bbox"]}, example)
    grounding.update(image=bridge["image"], target=bridge["bbox"],
                     predicted=json.loads(example["grounding"][0]), iou=grounding["accuracy"])

    reconstructed = reconstruct(**scene, seed=CONFIG["reconstruction_seed"])
    vqa = score_group("vqa", {"options": list(roads["options"]), "labels": roads["labels"]}, example)
    vqa.update(image=roads["image"], options=len(roads["options"]),
               selected=example["vqa"][0].replace(" ", "").split(","), correct=roads["labels"],
               reconstructed_options=len(reconstructed["options"]),
               reconstructed_labels=reconstructed["labels"])
    summary = {"description": example["description"], "group_size": CONFIG["rollouts"],
               "grounding": grounding, "vqa": vqa}
    out.mkdir(parents=True, exist_ok=True)
    (out / "reconstructed_vqa.json").write_text(
        json.dumps(reconstructed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "grpo.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
