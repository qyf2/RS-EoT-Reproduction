"""断点续传 RS-EoT-7B，验证官方文件清单，依赖系统 curl。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
REVISION = "533a0eb7bc1976a16f1cd6f77f77d648db85dab8"


def matches(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "lfs" in item:
        expected = item["lfs"]["oid"]
        digest = hashlib.sha256()
    else:
        expected = item["oid"]
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4194304), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def download(item, args):
    dest = args.output / item["path"]
    if dest.exists():
        if not matches(dest, item):
            raise ValueError(f"已有文件校验不通过，请另存后重试：{dest}")
        print("verified", dest.name, flush=True)
        return
    if args.check:
        raise FileNotFoundError(dest)
    url = f"{args.endpoint.rstrip('/')}/ShaoRun/RS-EoT-7B/resolve/{REVISION}/{dest.name}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(8):
        if matches(tmp, item):
            tmp.replace(dest)
            print("verified", dest.name, flush=True)
            return
        if tmp.exists() and tmp.stat().st_size >= item["size"]:
            tmp.unlink()
        print("fetch", dest.name, i + 1, flush=True)
        result = subprocess.run(["curl.exe" if os.name == "nt" else "curl",
                                 "--fail", "-LsS", "--connect-timeout", "20", "--speed-time", "45",
                                 "--speed-limit", "2048", "-C", "-", "-o", str(tmp), url])
        if result.returncode:
            time.sleep(min(3 * (i + 1), 15))
    if not matches(tmp, item):
        raise RuntimeError(f"未完成下载或校验失败：{dest.name}，可重跑续传")
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--output", type=Path, default=ROOT / "models/RS-EoT-7B")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    files = json.loads((ROOT / "data/model_files.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item: download(item, args), sorted(files, key=lambda f: -f["size"])))
