"""Tests for config loading and validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag.config import load_config


class TestConfig(unittest.TestCase):
    """Verify config.yaml loads cleanly and invalid values are rejected."""

    def test_load_default_config(self) -> None:
        config = load_config()
        self.assertEqual(config.app.project_id, "PCSE28-005")
        self.assertEqual(config.embeddings.model_name, "BAAI/bge-small-en-v1.5")
        self.assertEqual(config.chunking.target_tokens, 400)
        self.assertEqual(config.chunking.overlap_tokens, 60)
        self.assertEqual(config.chunking.max_tokens, 512)
        self.assertEqual(config.llm.provider, "ollama")
        self.assertEqual(config.llm.model_name, "qwen2.5:1.5b")
        self.assertEqual(config.llm.fallback_model_name, "qwen2.5:0.5b")
        self.assertEqual(config.ingestion.ocr_pdf_dpi, 200)
        self.assertAlmostEqual(config.retrieval.min_similarity_score, 0.30)
        self.assertIn("could not find", config.llm.not_found_message.lower())
        self.assertIn("data", config.llm.system_prompt.lower())
        self.assertTrue(config.offline.hf_hub_offline)
        self.assertFalse(config.offline.chroma_anonymized_telemetry)
        self.assertFalse(config.offline.streamlit_gather_usage_stats)
        self.assertTrue(config.app.chroma_dir.is_absolute())

    def test_missing_config_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_config(Path("nonexistent_config.yaml"))

    def test_invalid_chunk_overlap_raises(self) -> None:
        repo_cfg = Path(__file__).resolve().parent.parent / "config.yaml"
        content = repo_cfg.read_text(encoding="utf-8")
        broken = content.replace("overlap_tokens: 60", "overlap_tokens: 450")
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "config.yaml"
            bad_path.write_text(broken, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_path)

    def test_target_exceeding_max_tokens_raises(self) -> None:
        repo_cfg = Path(__file__).resolve().parent.parent / "config.yaml"
        content = repo_cfg.read_text(encoding="utf-8")
        broken = content.replace("target_tokens: 400", "target_tokens: 600")
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "config.yaml"
            bad_path.write_text(broken, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_path)

    def test_missing_llm_model_name_raises(self) -> None:
        repo_cfg = Path(__file__).resolve().parent.parent / "config.yaml"
        content = repo_cfg.read_text(encoding="utf-8")
        broken = content.replace('  model_name: "qwen2.5:1.5b"\n', "")
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "config.yaml"
            bad_path.write_text(broken, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_path)


if __name__ == "__main__":
    unittest.main()
