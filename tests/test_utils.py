"""Tests for hashing, chunk IDs, file type detection, and directories."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from rag.config import load_config
from rag.models import FileType
from rag.utils import compute_file_hash, detect_file_type, make_chunk_id


class TestUtils(unittest.TestCase):
    """Verify deterministic hashing, IDs, and extension mapping."""

    def test_compute_file_hash_matches_sha256(self) -> None:
        payload = b"offline multimodal rag sample bytes"
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.bin"
            sample.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(compute_file_hash(sample), expected)

    def test_make_chunk_id_is_deterministic(self) -> None:
        file_hash = "0123456789abcdef0123456789abcdef"
        self.assertEqual(make_chunk_id(file_hash, 0), "0123456789ab_0000")
        self.assertEqual(make_chunk_id(file_hash, 12), "0123456789ab_0012")

    def test_detect_file_type(self) -> None:
        cfg = load_config()
        self.assertEqual(detect_file_type("a.PDF", cfg.ingestion), FileType.PDF)
        self.assertEqual(detect_file_type("b.docx", cfg.ingestion), FileType.DOCX)
        self.assertEqual(detect_file_type("c.doc", cfg.ingestion), FileType.DOC)
        self.assertEqual(detect_file_type("d.png", cfg.ingestion), FileType.IMAGE)
        self.assertEqual(detect_file_type("e.mp3", cfg.ingestion), FileType.AUDIO)
        with self.assertRaises(ValueError):
            detect_file_type("f.mp4", cfg.ingestion)


if __name__ == "__main__":
    unittest.main()
