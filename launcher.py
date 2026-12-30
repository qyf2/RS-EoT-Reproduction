"""双击启动的中文菜单。只依赖 Python 标准库，实验在独立子进程中运行。"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/RS-EoT-7B"
MENU = {
    "1": ("离线复算样例并生成图文报告", ("run.py",), "results/index.html"),
    "2": ("现场演示棒球场计数和储罐定位", ("run.py", "--demo"), "rerun/demo/index.html"),
    "3": ("重新运行 18 条定位与 2 道计数", ("run.py", "--predict"), "rerun/index.html"),
    "4": ("断点续跑并重新评分", ("run.py", "--resume"), "rerun/index.html"),
    "5": ("用飞机示范验证 SFT 前向损失", ("run.py", "--sft-check"), None),
    "6": ("运行全部单元测试", ("-m", "unittest", "discover", "-s", "tests", "-v"), None),
    "7": ("下载或校验 10 张演示图像", ("prepare_demo.py",), None),
}


def read_key():
    """控制台单键选择，标准输入重定向时逐行读取。"""
    if os.name == "nt" and sys.stdin.isatty():
        import msvcrt
        while True:
            key = msvcrt.getwch()
            if key in ("\0", "\xe0"):
                msvcrt.getwch()
                continue
            if key in ("\r", "\n"):
                continue
            if key == "\x03":
                raise KeyboardInterrupt
            print(key if key.isprintable() else "")
            return key.lower()
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line.strip().lower()


def preflight(key):
    if key == "7":
        return None
    if key in ("1", "2", "3", "4", "6") and not (ROOT / "data/demo/images").is_dir():
        return "请先按 7 下载演示图像，或按 README.md 从上游项目导入。"
    if key in ("2", "3", "4", "5"):
        if not (MODEL / "config.json").is_file() or len(list(MODEL.glob("pytorch_model-*.bin"))) != 4:
            return ("缺少 RS-EoT-7B 权重。请按 README.md 配置显卡环境并运行 python download_model.py。\n"
                    "可先按 1 复算样例，再按 R 查看报告。")
    if importlib.util.find_spec("PIL") is None:
        return ("缺少 Pillow。请按 README.md 建立环境，执行以下命令后重新打开菜单。\n"
                "  python -m venv .venv\n"
                r"  .\.venv\Scripts\python.exe -m pip install -r requirements.txt" "\n"
                "依赖安装成功后按 1 复算样例。")
    if key in ("2", "3", "4", "5"):
        modules = ("torch", "torchvision", "transformers", "accelerate", "qwen_vl_utils", "bitsandbytes")
        if any(importlib.util.find_spec(name) is None for name in modules):
            return "显卡依赖不完整。请按 README.md 安装 CUDA 版 PyTorch 和 requirements-gpu.txt。"
    return None


def run_option(key):
    title, args, report = MENU[key]
    issue = preflight(key)
    if issue:
        print(issue)
        return None
    print(f"\n正在执行 {title}。", flush=True)
    if key in ("2", "3", "5"):
        print("正在准备本地模型，加载期间请保留此窗口。", flush=True)
    code = subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", *args], cwd=ROOT).returncode
    if code:
        print(f"\n该项未完成（退出码 {code}）。请查看上方信息，可继续选择其他项目。")
        return None
    print(f"\n第 {key} 项已完成。")
    return ROOT / report if report else None


def menu():
    latest = ROOT / "results/index.html"
    while True:
        print("\n  RS-EoT  遥感图像理解与多阶段推理训练\n")
        for key, (title, _, _) in MENU.items():
            print(f"  {key}. {title}")
        print("  R. 打开最近的实验报告")
        print("  0. 退出\n")
        print("请选择 [1-7/R/0]  ", end="", flush=True)
        try:
            choice = read_key()
            if choice == "0":
                print("已退出实验菜单。")
                return
            if choice == "r":
                if not latest.is_file():
                    print("尚无对应报告，请先选择第 1 项。")
                elif os.name == "nt":
                    os.startfile(str(latest))
                else:
                    print(latest)
            elif choice in MENU:
                report = run_option(choice)
                if report is not None:
                    latest = report
                    print(f"按 R 查看图文结果　{latest.relative_to(ROOT)}")
            else:
                print("无效选项，请按 1 至 7、R 或 0。")
        except EOFError:
            return
        except KeyboardInterrupt:
            print("\n操作已中断，可重新选择。")
        except OSError as exc:
            print(f"\n无法执行当前操作。{exc}")


if __name__ == "__main__":
    menu()
