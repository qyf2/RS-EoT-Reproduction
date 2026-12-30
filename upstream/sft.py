"""为带 qwen2_vl_thinking 模板的 LLaMA-Factory 准备全参数监督微调。"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from socratic import decode_all, load, save, validate_record


def prepare(records: Path, output: Path, base=None, deepspeed=None) -> int:
    """只生成训练目录，绝对路径在实际训练机上解析。"""
    records, output = records.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"请使用新目录：{output}")
    samples = load(records)
    if not samples:
        raise ValueError("没有用于监督微调的图文示范")
    for row in samples:
        validate_record(row)
        path = Path(row["images"][0])
        # 全量集的 images 路径相对 messages.json，重放样例的 data 路径相对项目根目录。
        path = (ROOT if path.parts[:1] == ("data",) else records.parent) / path
        row["images"] = [str(path.resolve())]
    decode_all(Path(row["images"][0]) for row in samples)
    cfg = load(ROOT / "configs/sft.json")
    if base:
        cfg["model_name_or_path"] = str(Path(base).resolve()) if Path(base).is_dir() else base
    if deepspeed:
        if not deepspeed.is_file():
            raise FileNotFoundError(deepspeed)
        cfg["deepspeed"] = str(deepspeed.resolve())
    cfg.update(dataset="rs_eot", dataset_dir=str(output), output_dir=str(output / "checkpoint"))
    info = {
        "file_name": "samples.json",
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content",
                 "user_tag": "user", "assistant_tag": "assistant"},
    }
    output.mkdir(parents=True)
    save(output / "samples.json", samples)
    save(output / "dataset_info.json", {"rs_eot": info})
    save(output / "train.json", cfg)
    return len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "data/training/messages.json",
                        help="可替换为由 traces.py 导出的 accepted.json")
    parser.add_argument("--out", required=True, type=Path, help="新建训练目录")
    parser.add_argument("--base", help="本地基座模型目录或模型名称")
    parser.add_argument("--deepspeed", type=Path, help="可选的 DeepSpeed JSON 配置路径")
    args = parser.parse_args()
    n = prepare(args.records, args.out, args.base, args.deepspeed)
    print(f"已准备 {n} 条图文示范。以下命令用于在训练环境中启动监督微调：")
    print(f'llamafactory-cli train "{args.out.resolve() / "train.json"}"')


if __name__ == "__main__":
    main()
