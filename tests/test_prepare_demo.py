"""演示影像准备流程，测试时既不联网也不依赖已下载的图像。"""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import prepare_demo as demo


class DemoTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "离线 副本"
        self.output = Path(temp.name) / "演示"
        self.images = self.source / demo.UPSTREAM
        self.images.mkdir(parents=True)
        self.data = demo.manifest()
        for item in self.data["files"]:
            content = item["name"].encode("ascii")
            (self.images / item["name"]).write_bytes(content)
            item.update(size=len(content), sha256=hashlib.sha256(content).hexdigest())
        self.first = self.data["files"][0]["name"]

    def prepare(self, **kwargs):
        with patch.object(demo, "manifest", return_value=self.data), \
                patch.object(demo, "urlopen", side_effect=AssertionError("意外联网")), \
                redirect_stdout(io.StringIO()):
            demo.prepare(self.output, **kwargs)

    def test_manifest_covers_questions(self):
        questions = json.loads((demo.DEMO / "questions.json").read_text(encoding="utf-8"))
        files = demo.manifest()["files"]
        self.assertEqual({r["image"] for r in questions}, {item["name"] for item in files})
        for item in files:
            self.assertRegex(item["sha256"], "^[a-f0-9]{64}$")
            self.assertRegex(item["git_blob_sha"], "^[a-f0-9]{40}$")

    def test_offline_import_and_skip(self):
        self.prepare(source=self.source)
        self.assertEqual(len(list(self.output.glob("*.png"))), 10)
        (self.images / self.first).unlink()
        self.prepare(source=self.source)
        self.prepare()
        self.prepare(check=True)

    def test_check_is_read_only_and_rejects_same_size_damage(self):
        with self.assertRaises(FileNotFoundError):
            self.prepare(check=True)
        self.assertFalse(self.output.exists())
        self.prepare(source=self.source)
        corrupted = self.output / self.first
        malformed = b"x" * corrupted.stat().st_size
        corrupted.write_bytes(malformed)
        with self.assertRaises(ValueError):
            self.prepare(check=True)
        with self.assertRaises(ValueError):
            self.prepare(source=self.source)
        self.assertEqual(corrupted.read_bytes(), malformed)

    def test_corrupt_source_leaves_no_partial_files(self):
        (self.images / self.first).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.prepare(source=self.source)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_download_checks_bytes_and_falls_back_to_pinned_blob(self):
        item = self.data["files"][0]
        content = self.first.encode("ascii")
        with patch.object(demo, "urlopen", side_effect=[io.BytesIO(b"error"), io.BytesIO(content)]) as request:
            self.assertEqual(demo.download(self.data, item), content)
        first, second = (call.args[0].full_url for call in request.call_args_list)
        self.assertIn(self.data["commit"], first)
        self.assertTrue(second.endswith("/git/blobs/" + item["git_blob_sha"]))
        with patch.object(demo, "urlopen", side_effect=OSError("断网")), self.assertRaises(OSError):
            demo.download(self.data, item)


if __name__ == "__main__":
    unittest.main()
