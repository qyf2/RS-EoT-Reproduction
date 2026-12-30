"""用内存图片和模拟的 Parquet 行测试转换，基础环境也可离线执行。"""

import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image

import prepare_sft as sft


def sample(query, response):
    buffer = io.BytesIO()
    Image.new("RGB", (3, 4), "red").save(buffer, format="PNG")
    return {"query": query, "response": response, "image": {"bytes": buffer.getvalue()}}


class PrepareSFTTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "train.parquet"
        self.source.write_bytes(b"offline fixture")
        self.output = self.root / "data"
        self.rows = [sample("<image>飞机数量？", "one"), sample("<image>船只数量？", "two")]
        self.digest = hashlib.sha256(self.source.read_bytes()).hexdigest()

    def convert(self, rows):
        with patch.object(sft, "SHA256", self.digest), patch.object(sft, "ROW_COUNT", 2), \
                patch.object(sft, "iter_rows", return_value=iter(rows)) as reader, \
                patch.object(sft, "download") as downloader, redirect_stdout(io.StringIO()):
            sft.prepare(self.output, self.source)
            downloader.assert_not_called()
            reader.assert_called_once_with(self.source)

    def test_offline_roundtrip_and_no_overwrite(self):
        self.output.mkdir()
        note = self.output / "README.md"
        note.write_bytes(b"keep")
        self.convert(self.rows)
        manifest = self.output / "messages.json"
        records = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(len(records), 2)
        for index, record in enumerate(records):
            self.assertEqual(record["messages"], [
                {"role": "user", "content": self.rows[index]["query"]},
                {"role": "assistant", "content": self.rows[index]["response"]},
            ])
            self.assertEqual(record["images"], [f"images/{index}.jpg"])
            with Image.open(self.output / record["images"][0]) as image:
                self.assertEqual((image.format, image.size), ("JPEG", (3, 4)))
        with patch.object(sft, "download") as download, self.assertRaises(FileExistsError):
            sft.prepare(self.output)
        download.assert_not_called()
        self.assertEqual(note.read_bytes(), b"keep")
        self.assertEqual(records, json.loads(manifest.read_text(encoding="utf-8")))

    def test_protect_images_without_manifest(self):
        images = self.output / "images"
        images.mkdir(parents=True)
        (images / "0.jpg").write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.convert(self.rows)
        self.assertEqual((images / "0.jpg").read_bytes(), b"keep")

    def test_bad_download_rejected_before_read(self):
        hub = Mock()
        hub.hf_hub_download.return_value = str(self.source)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                patch.object(sft, "iter_rows") as reader, self.assertRaisesRegex(ValueError, "SHA256"):
            sft.prepare(self.output)
        hub.hf_hub_download.assert_called_once_with(
            repo_id=sft.DATASET, repo_type="dataset", filename="train.parquet", revision=sft.REVISION,
        )
        reader.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_incomplete_dataset_not_published(self):
        with self.assertRaisesRegex(ValueError, "记录数"):
            self.convert(self.rows[:1])
        self.assertEqual(list(self.output.iterdir()), [])

    def test_invalid_image_not_published(self):
        self.rows[1]["image"]["bytes"] = b"invalid image"
        with self.assertRaises(OSError):
            self.convert(self.rows)
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
