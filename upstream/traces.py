"""合并已有的 SocraticAgent 对话；不发起外部请求。"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from socratic import load, replay, save, synthesize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="可选的 SocraticAgent 原始 JSON 数组或 JSONL")
    parser.add_argument("--images", type=Path, default=ROOT / "data/demo/images")
    parser.add_argument("--out", type=Path, default=ROOT / "work/traces")
    args = parser.parse_args()
    if args.input:
        if args.input.suffix.lower() == ".jsonl":
            with args.input.open(encoding="utf-8-sig") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        else:
            rows = load(args.input)
        images = args.images.resolve()
        prefix = images.relative_to(ROOT) if images.is_relative_to(ROOT / "data") else images
        samples, audit = synthesize(rows, images, str(prefix))
        args.out.mkdir(parents=True, exist_ok=True)
        save(args.out / "accepted.json", samples)
        save(args.out / "trajectory_audit.json", audit)
    else:
        samples, audit = replay(ROOT / "data/demo", args.out)
    print(f"共 {len(audit)} 条交互，通过验证 {len(samples)} 条")
    print(args.out / "accepted.json")
    if not samples:
        raise SystemExit("没有可供监督训练使用的有效示范。")


if __name__ == "__main__":
    main()
