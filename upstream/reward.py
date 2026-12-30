"""RS-EoT 目标定位与多选问答奖励。EasyR1 通过 compute_score 批量调用。"""

import json
import math
import re


THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
LETTER = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z](?![A-Za-z0-9_])")


def answer_tail(response):
    """完整推理块之后的答案。None 表示格式缺失，空串表示显式空选。"""
    blocks = list(THINK.finditer(response))
    if not blocks:
        return None
    return response[blocks[-1].end():].strip()


def valid_box(box):
    return (
        isinstance(box, (list, tuple)) and len(box) == 4
        and all(type(x) in (float, int) and math.isfinite(x) for x in box)
        and box[0] < box[2] and box[1] < box[3]
    )


def parse_box(text):
    for match in re.finditer(r"\[[^\[\]]*\]", text):
        try:
            box = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if valid_box(box):
            return box
    return None


def iou(left, right):
    width = min(left[2], right[2]) - max(left[0], right[0])
    height = min(left[3], right[3]) - max(left[1], right[1])
    overlap = max(width, 0) * max(height, 0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return overlap / (left_area + right_area - overlap)


def combine(accuracy, fmt):
    return {"overall": 0.9 * accuracy + 0.1 * fmt, "accuracy": accuracy, "format": fmt}


def grounding_score(response, bbox):
    """预测与真值均为同一坐标系下的连续 xyxy 边界框。"""
    if not valid_box(bbox):
        raise ValueError("参考框应为 [x1,y1,x2,y2]，宽高必须为正。")
    tail = answer_tail(response)
    pred = parse_box(tail or "")
    fmt = (int(tail is not None) + int(pred is not None)) / 2
    return combine(iou(pred, bbox) if pred else 0.0, fmt)


def vqa_score(response, options, labels):
    """按选项集合计算 1 减归一化汉明距离，越界选项触发准确率硬零。"""
    allowed, gold = set(options), set(labels)
    if not allowed or len(allowed) != len(options) or not gold <= allowed:
        raise ValueError("选项集合为空或正确标签越界。")
    tail = answer_tail(response)
    if tail is None:
        return combine(0.0, 0.0)

    predicted = set()
    if tail:
        for line in reversed(tail.splitlines()):
            predicted = {letter.upper() for letter in LETTER.findall(line)}
            if predicted:
                break
        if not predicted or not predicted <= allowed:
            return combine(0.0, 1.0)
    return combine(1 - len(predicted ^ gold) / len(allowed), 1.0)


def compute_score(reward_inputs, *, think_in_prompt=False):
    """EasyR1 批量奖励接口，兼容经过 NumPy 整理的标签数组。"""
    results = []
    for item in reward_inputs:
        gt = item["ground_truth"]
        response = item["response"]
        # 某些 SFT 模板把开始标签放在输入末尾，EasyR1 只传入新生成的词元。
        if think_in_prompt and not response.lstrip().startswith("<think>"):
            response = "<think>" + response
        if "bbox" in gt:
            results.append(grounding_score(response, list(map(float, gt["bbox"]))))
        else:
            results.append(vqa_score(response, gt["options"], gt["labels"]))
    return results
