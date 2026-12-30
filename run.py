"""RS-EoT 遥感图像推理复现。默认用已生成的模型回答重新计算结果。"""
import argparse
from pathlib import Path
import subprocess
import sys

import benchmarks
import grpo
import socratic
from evaluate import evaluate, read, save
from report import render, render_demo

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
EXAMPLES = ROOT / "examples"
MODEL = ROOT / "models/RS-EoT-7B"


def generate(model, destination, demo, resume):
    tasks = DATA / ("demo_tasks.json" if demo else "tasks.json")
    if resume and destination.is_file():
        previous = read(destination)
        if len(previous["results"]) == len(read(tasks)):
            # 由 predict.py 完整核验续跑配置与每条题面，无需再次加载权重。
            print("检查已完成的预测清单。", flush=True)
    if not (model / "config.json").is_file() or len(list(model.glob("pytorch_model-*.bin"))) != 4:
        raise FileNotFoundError("请先运行 download_model.py 准备 RS-EoT-7B，或传入 --model 目录。")
    command = [sys.executable, "-B", "-X", "utf8", "-u", str(ROOT / "upstream/predict.py"),
               "--model", str(model), "--nf4", "--device-map", "cuda:0",
               "--tasks", str(tasks), "--max-new-tokens", "1024", "--out", str(destination)]
    if resume:
        command.append("--resume")
    subprocess.run(command, check=True, cwd=ROOT)


def pipeline(out, predictions):
    info = socratic.run(DATA, out)
    print(f"1  苏格拉底式提问与思维链　{info['accepted']}/{info['trajectories']} 条示例通过筛选，"
          f"场区分隔物为 {info['road']['answer']}")
    print(f"2  SFT　{info['sft_records']} 条图文示范，全部解码通过。飞机示范答案 {info['airplane']['answer']}")
    methods = grpo.run(DATA, out)
    print(f"3  两阶段 GRPO 算例　定位奖励 {methods['grounding']['reward']:.3f}，"
          f"问答奖励 {methods['vqa']['reward']:.3f}，同图重构 {methods['vqa']['reconstructed_options']} 项")
    papers = benchmarks.run(DATA, out)
    print("4  文献基准　已计算原文基准和分阶段消融的差值")
    scores, loc, counts = evaluate(DATA, predictions, out)
    stats = dict(socratic=info, grpo=methods, literature=papers, model=scores)
    save(out / "summary.json", stats)
    render(DATA, out, stats, loc, counts)
    g = scores["grounding"]
    print(f"5  RS-EoT-7B 评分　{g['scenes']} 幅，{g['n']} 条定位，目标 mIoU {g['matched']:.4f}，"
          f"同图错配 {g['within_scene']:.4f}，优于同图其他目标 {g['preferred']}，"
          f"中心命中 {g['center_hit']}，IoU > 0.5 共 {g['gt50']} 条")
    for item in counts:
        print(f"   {item['label']}　回答 {item['answer'] or '无有效答案'}，参考 {item['reference']}")
    print(f"本地报告　{out / 'index.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict", action="store_true", help="从头推理全部 18 条定位与 2 道计数")
    mode.add_argument("--resume", action="store_true", help="接续上次完整实验的预测")
    mode.add_argument("--demo", action="store_true", help="仅生成棒球场和储罐两道演示题")
    mode.add_argument("--sft-check", action="store_true", help="对飞机示范做一次无梯度前向核验")
    mode.add_argument("--replay", type=Path, metavar="JSON", help="指定 20 题的预测文件离线评分")
    parser.add_argument("--model", type=Path, default=MODEL, help="本机 RS-EoT-7B 目录")
    parser.add_argument("--out", type=Path, help="指定结果目录")
    args = parser.parse_args()
    fresh = args.predict or args.resume or args.demo or args.sft_check
    base = ROOT / "rerun" if fresh or args.replay else RESULTS
    out = (args.out or (base / "demo" if args.demo else base)).resolve()
    if out == EXAMPLES or EXAMPLES in out.parents:
        parser.error("请另选 --out，避免替换随包附带的完整推理结果。")
    if out == DATA or DATA in out.parents:
        parser.error("请将结果目录与输入数据分开。")
    if args.sft_check:
        from check_sft import verify
        verify(args.model.resolve(), out / "sft_forward.json")
        return
    if not all((DATA / task["image"]).is_file() for task in read(DATA / "tasks.json")):
        parser.error("请先运行 python prepare_demo.py 下载 10 张演示图像，或使用 --source 导入上游目录。")
    if fresh:
        path = out / "predictions.json"
        generate(args.model.resolve(), path, args.demo, args.resume)
        if args.demo:
            _, loc, counts = evaluate(DATA, path, out, demo=True)
            render_demo(DATA, out, loc, counts)
            print(f"棒球场计数 {counts[0]['answer']}，参考 {counts[0]['reference']}")
            print(f"储罐框 {loc[0]['prediction_px']}，IoU {loc[0]['matched']:.4f}")
            print(out)
            return
    else:
        path = args.replay or EXAMPLES / "predictions.json"
    pipeline(out, path)


if __name__ == "__main__":
    main()
