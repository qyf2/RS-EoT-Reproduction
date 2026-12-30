"""依据 Shao 等的公开表格计算基准差值和相邻训练阶段的变化量。"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QA = ("Avg@5", "Conv@5", "Pass@5")
METRICS = QA + ("IoU@50", "mIoU")
STAGES = ("基座模型", "监督微调", "定位强化学习", "问答强化学习")


def difference(after, before):
    """得分以百分数表示，差值以百分点表示，保留两位小数。"""
    for x in (after, before):
        if type(x) not in (int, float) or not 0 <= x <= 100:
            raise ValueError(f"百分数超出范围或格式不正确：{x!r}")
    return round(after - before, 2)


def run(data: Path, out: Path) -> dict:
    """读取公开文献数据，保留来源和原值，另存差值。"""
    source = data / "literature.json"
    target = out / "literature.json"
    if source.resolve() == target.resolve():
        raise ValueError("文献数据目录和输出目录必须分开。")
    tables = json.loads(source.read_text(encoding="utf-8"))
    for entry in tables["benchmarks"]:
        entry["delta_pp"] = difference(entry["eot"], entry["base"])

    # 分阶段消融和主实验来自不同表格，终点分数分别使用各自表中的数据。
    stages = tables["stages"]
    if tuple(row["stage"] for row in stages) != STAGES:
        raise ValueError("训练阶段缺失或顺序与原文表 4 不符。")
    stages[0]["delta_pp"] = {}
    for previous, current in zip(stages, stages[1:]):
        current["delta_pp"] = {
            key: difference(current[key], previous[key]) for key in METRICS
        }

    for key in ("synthesis", "reconstruction"):
        pair = tables[key]
        pair["delta_pp"] = {
            m: difference(pair["proposed"][m], pair["baseline"][m]) for m in QA
        }

    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(tables, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return tables


if __name__ == "__main__":
    result = run(ROOT / "data", ROOT / "results")
    print("文献数据与增量计算（单位为百分点）")
    print(result["source"])
    for entry in result["benchmarks"]:
        print(f"{entry['dataset']} {entry['metric']}  {entry['delta_pp']:+.2f}")
    for row in result["stages"][1:]:
        changes = row["delta_pp"]
        print(f"{row['stage']} 相对上一阶段  Avg@5 {changes['Avg@5']:+.2f}  mIoU {changes['mIoU']:+.2f}")
    for key in ("synthesis", "reconstruction"):
        pair = result[key]
        print(f"{pair['proposed']['method']} 相对 {pair['baseline']['method']}  "
              f"Avg@5 {pair['delta_pp']['Avg@5']:+.2f}")
