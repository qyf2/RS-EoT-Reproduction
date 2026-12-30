"""下载、离线导入或校验 10 张 VRSBench 演示影像。仅依赖 Python 标准库。"""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

DEMO = Path(__file__).resolve().parent / "data/demo"
UPSTREAM = "SocraticAgent/demo_data/images"


def manifest():
    data = json.loads((DEMO / "assets.json").read_text(encoding="utf-8"))
    names = [item["name"] for item in data["files"]]
    if (len(names) != 10 or len(set(names)) != 10
            or any(not re.fullmatch(r"[A-Z0-9_]+\.png", name) for name in names)):
        raise ValueError("影像清单应包含 10 个不同的 PNG 文件名。")
    return data


def verify(content, item):
    if len(content) != item["size"] or hashlib.sha256(content).hexdigest() != item["sha256"]:
        raise ValueError(f"{item['name']} 的文件大小或 SHA-256 与固定版本不符。")


def download(data, item):
    repo = data["repository"]
    urls = (
        f"https://raw.githubusercontent.com/{repo}/{data['commit']}/{UPSTREAM}/{item['name']}",
        f"https://api.github.com/repos/{repo}/git/blobs/{item['git_blob_sha']}",
    )
    for url in urls:
        try:
            request = Request(url, headers={"Accept": "application/vnd.github.raw+json"})
            with urlopen(request, timeout=45) as response:
                content = response.read(item["size"] + 1)
            verify(content, item)
            return content
        except (OSError, HTTPException, ValueError) as exc:
            reason = str(exc)
    raise OSError(f"下载 {item['name']} 失败，{reason}。可用 --source 从上游项目离线导入。")


def prepare(output, source=None, check=False):
    data = manifest()
    missing = []
    for item in data["files"]:
        path = output / item["name"]
        if path.exists() or path.is_symlink():
            try:
                verify(path.read_bytes(), item)
            except ValueError as exc:
                raise ValueError(f"{exc} 已保留原文件，请另存后重试。") from exc
        else:
            missing.append(item)
    if missing and check:
        raise FileNotFoundError("缺少影像，" + "、".join(item["name"] for item in missing))
    if missing:
        print(f"准备 {len(missing)} 张影像，已有 {10 - len(missing)} 张通过校验。", flush=True)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as stage:
            def fetch(item):
                name = item["name"]
                if source is None:
                    content = download(data, item)
                else:
                    content = (source / UPSTREAM / name).read_bytes()
                    verify(content, item)
                (Path(stage) / name).write_bytes(content)
                print(f"已校验 {name}", flush=True)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(fetch, missing))
            for item in missing:
                dest = output / item["name"]
                if dest.exists() or dest.is_symlink():
                    verify(dest.read_bytes(), item)
                else:
                    (Path(stage) / dest.name).rename(dest)
    print(f"10 张演示影像均通过 SHA-256 校验，目录为 {output}。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", type=Path, help="已解压的 Asking_like_Socrates-main 根目录，全程离线。")
    mode.add_argument("--check", action="store_true", help="只校验现有影像，不联网、不写入。")
    parser.add_argument("--output", type=Path, default=DEMO / "images", help="默认写入 data/demo/images。")
    args = parser.parse_args()
    try:
        prepare(args.output, args.source, args.check)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"影像准备失败，{exc}\n")


if __name__ == "__main__":
    main()
