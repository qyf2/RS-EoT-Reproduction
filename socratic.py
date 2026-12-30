"""从多轮问答生成监督示范，并校验 RS-EoT-4K 的图文对。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re

from PIL import Image

ROOT = Path(__file__).resolve().parent
MAX_ROUNDS = 6
PREFIX = "Alright, I will reason in a self Q&A style and give the final reply."
TURN = re.compile(r"<thinking>(.*?)</thinking>\s*(.*)", re.S | re.I)
QUESTION = re.compile(r"<question>(.*?)</question>", re.S | re.I)
FINAL = re.compile(r"\[Final Answer\]\s*:\s*(.*)", re.S | re.I)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def check_image(path: Path):
    """解码像素，损坏或缺失的文件会中断校验。"""
    with Image.open(path) as image:
        image.load()


def decode_all(paths):
    """同时解码少量图像，遇到错误时保留原始文件异常。"""
    with ThreadPoolExecutor(max_workers=4) as workers:
        for _ in workers.map(check_image, paths):
            pass


def masked_cross_entropy(target_probabilities, mask):
    """掩码交叉熵。每个概率对应教师强制下该位置的目标词元。"""
    losses = []
    for prob, active in zip(target_probabilities, mask, strict=True):
        if active not in (0, 1):
            raise ValueError("监督掩码只能取 0 或 1")
        if active:
            if not 0 < prob <= 1:
                raise ValueError("受监督词元的目标概率应位于 (0,1]")
            losses.append(-math.log(prob))
    if not losses:
        raise ValueError("没有受监督的词元")
    return math.fsum(losses) / len(losses)


def merge(history: list, answer: str) -> str:
    """按轮次合并追问理由、当前视觉子问题与感知结果，最后附上模型答案。"""
    if not 2 <= len(history) <= MAX_ROUNDS:
        raise ValueError("示范须含观察轮与作答轮，合计至多六轮")
    segments = [PREFIX]
    for i, turn in enumerate(history, 1):
        parsed = TURN.fullmatch(turn["R_response"].strip())
        if i != turn["round"] or not parsed or not parsed[1].strip():
            raise ValueError(f"第 {i} 轮缺少提问理由或轮次错误")
        segments.append(parsed[1].strip())
        if i == len(history):
            final = FINAL.fullmatch(parsed[2])
            if not final or not answer or final[1].strip() != answer or turn.get("P_response"):
                raise ValueError("末轮与最终答案不一致")
        else:
            query = QUESTION.fullmatch(parsed[2])
            observation = (turn.get("P_response") or "").strip()
            if not query or parsed[2].lower().count("<question>") != 1 or not query[1].strip() or not observation:
                raise ValueError(f"第 {i} 轮须有一个提问和对应的图像观察")
            segments.extend([query[1].strip(), observation])
    # LLaMA-Factory 的 qwen2_vl_thinking 模板在助手前缀中补上 <think>。
    return " ".join(segments) + "</think>" + answer


def validate_record(sample: dict) -> str:
    user, assistant = sample["messages"]
    if (user["role"], assistant["role"]) != ("user", "assistant"):
        raise ValueError("对话角色应依次为 user、assistant")
    prompt, response = user["content"], assistant["content"]
    if len(sample["images"]) != 1 or prompt.count("<image>") != 1 or not prompt.replace("<image>", "").strip():
        raise ValueError("每条记录应有一张影像和一个带图像标记的问题")
    if "<think>" in response or response.count("</think>") != 1 or "<image>" in response:
        raise ValueError("响应与 qwen2_vl_thinking 模板不匹配")
    trace, answer = response.split("</think>")
    if not trace.strip() or not answer.strip():
        raise ValueError("思维链与最终答案均须非空")
    return answer.strip()


def synthesize(rows: list, images: Path, image_prefix: str):
    """重放已保存的交互，验证者判定只用于筛选，不作为助手答案。"""
    accepted, audit = [], []
    for item in rows:
        if item.get("error") and not item.get("image"):
            audit.append({"accepted": False, "decision": "ERROR", "id": item.get("id")})
            continue
        (_, name), = item["image"]
        if Path(name).name != name:
            raise ValueError("示范影像应使用文件名")
        check_image(images / name)
        loop = item.get("loop_result") or {}
        history = loop.get("chat_history") or []
        decision = history[-1].get("V_decision") if history else None
        answer = str(loop["final_answer"]).strip() if loop.get("final_answer") is not None else ""
        keep = bool(not item.get("error") and not loop.get("error") and loop.get("success") is True
                    and decision == "ACCEPT" and answer)
        prompt = (item.get("rewritten_query") or item["query"]).replace("[vqa]", "").strip()
        prompt = re.sub(r"<image>\s*", "<image>", prompt)
        audit.append({"image": name, "question": prompt.replace("<image>", ""), "answer": answer,
                      "gold": item["gt"], "rounds": len(history), "decision": decision, "accepted": keep})
        if keep:
            rec = {"images": [(Path(image_prefix) / name).as_posix()], "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": merge(history, answer)}]}
            validate_record(rec)
            accepted.append(rec)
    return accepted, audit


def replay(demo: Path, out: Path):
    rows = load(demo / "trajectories.json")
    questions = load(demo / "questions.json")
    pairs = {q["image"]: [m["value"].strip() for m in q["conversations"]] for q in questions}
    if len(pairs) != len(questions):
        raise ValueError("演示题存在重复图像")
    for row in rows:
        name = row["image"][0][1]
        if pairs.pop(name, None) != [row["query"].strip(), str(row["gt"]).strip()]:
            raise ValueError(f"示范与原始问题或标签不一致：{name}")
    if pairs:
        raise ValueError("缺少部分演示题的交互记录")
    accepted, audit = synthesize(rows, demo / "images", "data/demo/images")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "accepted.json", accepted)
    save(out / "trajectory_audit.json", audit)
    return accepted, audit


def training_dir(data: Path) -> Path:
    """仅当完整数据目录不存在时使用内置的一条示范。"""
    full = data / "training"
    if not full.exists():
        return data / "sample_sft"
    if not (full / "messages.json").is_file() or not (full / "images").is_dir():
        raise FileNotFoundError("data/training 数据不完整，请检查 prepare_sft.py 的输出。")
    return full


def run(data: Path, out: Path) -> dict:
    accepted, audit = replay(data / "demo", out)
    road = next(r for r in audit if r["image"] == "03527_0000.png")
    corpus = training_dir(data)
    samples = load(corpus / "messages.json")
    expected = 4333 if corpus.name == "training" else 1
    if len(samples) != expected:
        raise ValueError(f"{corpus} 应有 {expected} 条示范，读到 {len(samples)} 条")
    for i, row in enumerate(samples):
        if row["images"] != [f"images/{i}.jpg"]:
            raise ValueError(f"第 {i} 条记录与图像索引不一致")
        validate_record(row)
    decode_all(corpus / row["images"][0] for row in samples)
    first = samples[0]
    save(out / "sft_example.json", {**first, "images": [f"data/{corpus.name}/" + first["images"][0]]})
    cfg = load(ROOT / "configs/sft.json")
    return {
        "trajectories": len(audit), "accepted": len(accepted), "max_rounds": MAX_ROUNDS,
        "road": {"image": "demo/images/" + road["image"], "question": road["question"],
                 "answer": road["answer"], "rounds": road["rounds"]},
        "sft_mode": "full" if expected == 4333 else "sample",
        "sft_records": len(samples), "sft_images": len(samples),
        "airplane": {"image": corpus.name + "/" + first["images"][0],
                     "question": first["messages"][0]["content"].replace("<image>", "").strip(),
                     "answer": validate_record(first)},
        "epochs": cfg["num_train_epochs"], "learning_rate": cfg["learning_rate"],
    }
