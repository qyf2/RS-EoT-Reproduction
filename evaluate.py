"""同图错配按每题平均，其次按描述平均，缺失框计零。"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import unicodedata

from PIL import Image

from upstream.predict import extract_answer, extract_boxes
from upstream.reward import iou


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)


def valid(box, width, height):
    return (isinstance(box, list) and len(box) == 4
            and all(type(x) in (float, int) and math.isfinite(x) for x in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def category(question):
    for name, label in (("vehicle", "车辆"), ("storage tank", "储罐"),
                        ("baseball field", "棒球场"), ("expressway", "公路设施"),
                        ("overpass", "公路设施")):
        if name in question.lower():
            return label
    raise ValueError("未知地物类别 " + question)


def check_item(data, task, pred):
    """单独检查题面和原图，参考值不会进入模型输入。"""
    path = data / task["image"]
    with Image.open(path) as im:
        size = list(im.size)
    if (any(task[k] != pred[k] for k in ("id", "task", "question"))
            or path.name != pred["image"] or size != pred["image_size"]
            or pred.get("scale") is not None or task.get("scale") is not None
            or hashlib.sha256(path.read_bytes()).hexdigest() != pred["image_sha256"]):
        raise ValueError(f"预测与任务或图像不一致 {task['id']}")
    answer = extract_answer(pred["raw_output"], pred["truncated"], pred["think_in_prompt"])
    if answer != pred["answer"]:
        raise ValueError(f"原始输出与答案不一致 {task['id']}")
    boxes = extract_boxes(answer) if task["task"] == "grounding" else []
    if boxes != pred["boxes"]:
        raise ValueError(f"原始输出与坐标不一致 {task['id']}")
    if pred["truncated"] or not boxes or not valid(boxes[0], *size):
        return None
    return boxes[0]


def compare(box, size, ref, others):
    """B 是原图像素，T 是千分制。统一坐标后分别计算目标和错配 IoU。"""
    if not others:
        raise ValueError("同图错配至少需要另一个目标")
    if not all(valid(r, 1000, 1000) for r in [ref, *others]):
        raise ValueError("参考框超出千分制范围或面积为零")
    b = [v * 1000 / size[i % 2] for i, v in enumerate(box)] if box else None
    correct = iou(b, ref) if b else 0.0
    alt = [iou(b, r) if b else 0.0 for r in others]
    inside = bool(b) and all(ref[i] <= (b[i] + b[i+2]) / 2 <= ref[i+2] for i in (0, 1))
    return {"matched": correct, "within_scene": mean(alt), "best_other": max(alt),
            "preferred": correct > max(alt), "center_hit": inside, "gt50": correct > 0.5,
            "has_box": bool(b), "confused": correct < max(alt)}


def aggregate(rows):
    if not rows:
        raise ValueError("缺少定位结果")
    return dict(n=len(rows), scenes=len({r["image"] for r in rows}),
                matched=mean(r["matched"] for r in rows),
                within_scene=mean(r["within_scene"] for r in rows),
                **{k: sum(r[k] for r in rows)
                   for k in ("preferred", "center_hit", "gt50", "has_box", "confused")})


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(data: Path, predictions: Path, out: Path, *, demo=False):
    tasks = read(data / ("demo_tasks.json" if demo else "tasks.json"))
    refs = read(data / "references.json")
    labels = read(data / "labels_zh.json")
    report = read(predictions)
    outputs = {p["id"]: p for p in report["results"]}
    if (len(outputs) != len(tasks) or len(outputs) != len(report["results"])
            or set(outputs) != {t["id"] for t in tasks}):
        raise ValueError("预测清单中有重复、多余或缺失的任务")
    if not demo and (set(outputs) != set(refs) or set(refs) != set(labels)):
        raise ValueError("题面与参考标注清单不一致")
    by_scene = defaultdict(list)
    for t in read(data / "tasks.json"):
        if t["task"] == "grounding":
            by_scene[t["image"]].append(t["id"])
    ground, counts = [], []
    for task in tasks:
        key = task["id"]
        pred, ref = outputs[key], refs[key]
        box = check_item(data, task, pred)
        row = {"id": key, "image": pred["image"], "label": labels[key],
               "answer": pred["answer"], "truncated": pred["truncated"]}
        if task["task"] == "vqa":
            ans = unicodedata.normalize("NFKC", pred["answer"]).strip().rstrip("。.")
            counts.append(dict(row, reference=ref, correct=not pred["truncated"] and ans == str(ref)))
        else:
            others = [refs[k] for k in by_scene[task["image"]] if k != key]
            size = pred["image_size"]
            pixels = [v * size[i % 2] / 1000 for i, v in enumerate(ref)]
            ground.append(dict(row, group=category(task["question"]), prediction_px=box,
                               reference_px=pixels, **compare(box, size, ref, others)))
    groups = {g: aggregate([r for r in ground if r["group"] == g])
              for g in ("车辆", "储罐", "棒球场", "公路设施") if any(r["group"] == g for r in ground)}
    scores = {"model": report["model"], "grounding": aggregate(ground), "groups": groups,
              "counting": {"correct": sum(r["correct"] for r in counts), "n": len(counts)},
              "seconds": round(sum(p["seconds"] for p in outputs.values()), 3)}
    out.mkdir(exist_ok=True, parents=True)
    table(out / "grounding.csv", ground)
    table(out / "counting.csv", counts)
    if not demo:
        table(out / "by_category.csv", [dict(group=k, **v) for k, v in
                                   [*groups.items(), ("总体", scores["grounding"])]])
    save(out / "evaluation.json", scores)
    return scores, ground, counts
