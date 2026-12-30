"""覆盖实际批处理入口以及菜单分支。测试不加载显卡，也不打开桌面程序。"""
import contextlib
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import launcher


ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "启动实验.cmd"


class LauncherTests(unittest.TestCase):
    def test_ascii_bootstrap(self):
        raw = ENTRY.read_bytes()
        self.assertTrue(raw.isascii(), "中文菜单必须由 Python 输出，避免 cmd 截断多字节行")
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))
        self.assertIn(b"launcher.py", raw)

    @unittest.skipUnless(os.name == "nt", "Windows 批处理入口")
    def test_cmd_without_arguments_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 与文件关联相同的 /C 路径引用，默认菜单不能靠 --help 或 --demo 替代。
            cmd = f'"{os.environ["COMSPEC"]}" /d /s /c ""{ENTRY}""'
            child = subprocess.run(cmd, cwd=tmp, input=b"9\r\n0\r\n",
                                   capture_output=True, timeout=35, check=False)
        self.assertEqual(child.returncode, 0, child.stderr)
        output = child.stdout.decode("utf-8")
        self.assertFalse(child.stderr.strip(), child.stderr)
        self.assertEqual(re.findall(r"^\s*([0-7R])\. ", output, re.M), list("1234567R0") * 2)
        self.assertEqual(output.count("2. 现场演示棒球场计数和储罐定位"), 2)
        self.assertIn("无效选项", output)
        self.assertIn("已退出实验菜单", output)

    def test_single_key_dispatches_demo_then_returns(self):
        stdout = io.StringIO()
        with patch.object(launcher, "read_key", side_effect=["2", "0"]), \
             patch.object(launcher, "preflight", return_value=None), \
             patch.object(launcher.subprocess, "run") as child, contextlib.redirect_stdout(stdout):
            child.return_value.returncode = 0
            launcher.menu()
        self.assertEqual(child.call_args.args[0][-2:], ["run.py", "--demo"])
        self.assertEqual(stdout.getvalue().count("请选择"), 2)
        self.assertIn("第 2 项已完成", stdout.getvalue())

    def test_failed_task_and_invalid_choice_leave_menu_open(self):
        stdout = io.StringIO()
        with patch.object(launcher, "read_key", side_effect=["3", "x", "0"]), \
             patch.object(launcher, "preflight", return_value=None), \
             patch.object(launcher.subprocess, "run") as child, contextlib.redirect_stdout(stdout):
            child.return_value.returncode = 1
            launcher.menu()
        self.assertIn("退出码 1", stdout.getvalue())
        self.assertEqual(stdout.getvalue().count("请选择"), 3)
        self.assertIn("已退出实验菜单", stdout.getvalue())

    @unittest.skipUnless(os.name == "nt", "Windows 文件关联")
    def test_report_key_targets_last_successful_run(self):
        with tempfile.TemporaryDirectory() as d:
            demo = Path(d) / "index.html"
            demo.touch()
            with patch.object(launcher, "read_key", side_effect=["2", "5", "r", "0"]), \
                 patch.object(launcher, "ROOT", Path(d)), \
                 patch.object(launcher, "run_option", side_effect=[demo, None]), \
                 patch.object(launcher.os, "startfile") as start, contextlib.redirect_stdout(io.StringIO()):
                launcher.menu()
            start.assert_called_once_with(str(demo))


if __name__ == "__main__":
    unittest.main()
