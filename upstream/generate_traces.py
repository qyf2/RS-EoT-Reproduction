"""将 VRSBench 问答交给原仓库的 SocraticAgent，保存通过核验的轨迹。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


DEMO = Path(__file__).resolve().parents[1] / "data/demo"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Asking_like_Socrates-main 目录")
    parser.add_argument("--questions", type=Path, default=DEMO / "questions.json")
    parser.add_argument("--images", type=Path, default=DEMO / "images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2, help="原脚本从有效样本中随机抽取的数量上限")
    parser.add_argument("--run", action="store_true", help="执行在线生成，将影像与问题发往配置的模型接口")
    args = parser.parse_args()
    repo = args.repo.resolve()
    scripts = repo / "SocraticAgent"
    for path in [repo / "utils.py", scripts / "example_preproc.py",
                 scripts / "generation.py"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    out = args.out.resolve()
    if out.exists() or args.limit < 1:
        parser.error("需要一个新输出目录和正数样本上限。")
    samples = json.loads(args.questions.read_text(encoding="utf-8"))
    valid = [
        row for row in samples if len(row.get("conversations", [])) == 2
        and "[vqa]" in row["conversations"][0]["value"].lower()
        and (args.images / row["image"]).is_file()
    ]
    if not valid:
        parser.error("没有匹配的 VRSBench 问答与图像。")
    print(f"本地匹配 {len(valid)} 条，计划调用 {min(args.limit, len(valid))} 条。", flush=True)
    if not args.run:
        print("仅检查输入。添加 --run 才会启动模型服务调用。")
        return
    for name in ["OPENAI_BASE_URL", "OPENAI_API_KEY", "ARK_API_KEY"]:
        if not os.getenv(name):
            parser.error(f"缺少环境变量 {name}")
    out.mkdir(parents=True)
    parquet = out / "vqa.parquet"
    traces = out / "vqa.jsonl"

    def run(script, *params):
        subprocess.run([sys.executable, str(scripts / script), *map(str, params)],
                       cwd=repo, check=True)

    run("example_preproc.py", "--data_path", args.questions.resolve(),
        "--image_root", args.images.resolve(), "--out_path", parquet)
    run("generation.py", "--data-path", parquet, "--output-dir", out,
        "--concurrency", 2, "--max-loop", 6, "--current-task-samples", args.limit,
        "--verify-inst", "Require exact numeric answers and semantic equivalence for text.",
        "--image-meta-pre", "Remote sensing image\n")
    run_merge = Path(__file__).with_name("traces.py")
    subprocess.run([sys.executable, str(run_merge), "--input", str(traces),
                    "--images", str(args.images.resolve()), "--out", str(out)], check=True)


if __name__ == "__main__":
    main()
