"""从固定版本的 RS-EoT-4K 恢复监督微调数据，保留原始问答和行序。"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = "ShaoRun/RS-EoT-4K"
REVISION = "e2b016e75bda2921a3ed546a24d89b6a64af0ef9"
SHA256 = "1d4af7ae53812ce0b41607e062f5a452340e519d980d8c248dedd3d444d3b94b"
ROW_COUNT = 4333


def download():
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id=DATASET, repo_type="dataset", filename="train.parquet", revision=REVISION,
    ))


def verify(source):
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"SHA256 不匹配，请检查 {DATASET} 的版本 {REVISION} 及文件完整性。")


def iter_rows(source):
    import pyarrow.parquet as pq

    with pq.ParquetFile(source) as reader:
        for batch in reader.iter_batches(batch_size=16, columns=["query", "response", "image"]):
            yield from batch.to_pylist()


def check_output(output):
    for name in ("messages.json", "images"):
        path = output / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} 已存在。为保护已有数据，请用 --output 指定其他目录。")


def prepare(output, parquet=None):
    check_output(output)
    source = download() if parquet is None else parquet
    verify(source)
    print(f"SHA256 校验通过，开始转换 {DATASET}。", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        images = Path(tmp) / "images"
        images.mkdir()
        records = []
        for index, row in enumerate(iter_rows(source)):
            name = f"{index}.jpg"
            with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                image.save(images / name, format="JPEG")
            records.append({
                "messages": [
                    {"role": "user", "content": row["query"]},
                    {"role": "assistant", "content": row["response"]},
                ],
                "images": [f"images/{name}"],
            })
            if len(records) % 500 == 0:
                print(f"已转换 {len(records)} / {ROW_COUNT} 条。", flush=True)
        if len(records) != ROW_COUNT:
            raise ValueError(f"记录数异常，预期 {ROW_COUNT} 条，实际 {len(records)} 条。")
        # 完整解码后再发布，避免损坏的图片或中途失败留下可被误用的训练集。
        check_output(output)
        manifest = output / "messages.json"
        stream = manifest.open("x", encoding="utf-8", newline="\r\n")
        try:
            with stream:
                json.dump(records, stream, ensure_ascii=False, indent=2)
            images.rename(output / "images")
        except BaseException:
            manifest.unlink()
            raise
    print(f"完成，共 {len(records)} 条图文样本，保存到 {output}。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, help="本地 train.parquet 路径，指定后全程离线。")
    parser.add_argument("--output", type=Path, default=ROOT / "data/training",
                        help="输出目录，默认为项目内的 data/training。")
    args = parser.parse_args()
    try:
        prepare(args.output, args.parquet)
    except ImportError as exc:
        parser.exit(1, f"请先安装数据依赖 python -m pip install -r requirements-data.txt\n{exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"数据准备失败，{exc}\n")


if __name__ == "__main__":
    main()
