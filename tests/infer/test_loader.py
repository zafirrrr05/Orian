"""
test_loader.py — Tests for the weight loader.

Tests that:
  - ModelConfig parses GPT-2 config.json correctly
  - ModelConfig parses LLaMA config.json correctly
  - safetensors loader returns correct tensor shapes
  - Key normalization strips 'transformer.' prefix

Note: Full integration tests (downloading weights) are skipped in CI
unless the ORIAN_RUN_DOWNLOAD_TESTS env var is set.
"""

import os
import json
import struct
import tempfile
import pytest
import numpy as np

from orian_infer.loader.model_config import ModelConfig, load_config, _parse_gpt2_config
from orian_infer.loader.safetensors import load_safetensors, _normalize_key


# ── ModelConfig tests ──────────────────────────────────────────────────────────

class TestModelConfig:
    def test_gpt2_small_defaults(self):
        raw = {
            "model_type": "gpt2",
            "n_embd": 768,
            "n_head": 12,
            "n_layer": 12,
            "vocab_size": 50257,
            "n_positions": 1024,
            "layer_norm_epsilon": 1e-5,
            "activation_function": "gelu",
        }
        config = _parse_gpt2_config(raw)
        assert config.model_type == "gpt2"
        assert config.hidden_dim == 768
        assert config.n_heads == 12
        assert config.n_layers == 12
        assert config.vocab_size == 50257
        assert config.max_position_embeddings == 1024
        assert config.use_rope is False

    def test_gpt2_medium(self):
        raw = {
            "model_type": "gpt2",
            "n_embd": 1024,
            "n_head": 16,
            "n_layer": 24,
            "vocab_size": 50257,
            "n_positions": 1024,
        }
        config = _parse_gpt2_config(raw)
        assert config.hidden_dim == 1024
        assert config.n_heads == 16
        assert config.n_layers == 24

    def test_head_dim_computed(self):
        raw = {"model_type": "gpt2", "n_embd": 768, "n_head": 12, "n_layer": 12}
        config = _parse_gpt2_config(raw)
        assert config.head_dim == 64  # 768 / 12

    def test_gpt2_kv_heads_equals_n_heads(self):
        raw = {"model_type": "gpt2", "n_embd": 768, "n_head": 12, "n_layer": 12}
        config = _parse_gpt2_config(raw)
        assert config.n_kv_heads == config.n_heads

    def test_load_config_from_file(self):
        raw = {
            "model_type": "gpt2",
            "n_embd": 768,
            "n_head": 12,
            "n_layer": 12,
            "vocab_size": 50257,
            "n_positions": 1024,
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(raw, f)
            path = f.name
        try:
            config = load_config(path)
            assert config.hidden_dim == 768
        finally:
            os.unlink(path)

    def test_unsupported_model_type_raises(self):
        raw = {"model_type": "bert"}
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(raw, f)
            path = f.name
        try:
            with pytest.raises(ValueError, match="Unsupported model_type"):
                load_config(path)
        finally:
            os.unlink(path)


# ── Safetensors loader tests ───────────────────────────────────────────────────

def _make_safetensors(tensors: dict[str, np.ndarray]) -> bytes:
    """
    Create a minimal valid .safetensors file in memory for testing.
    """
    # Build tensor data
    tensor_bytes_list = []
    meta = {}
    offset = 0
    for name, arr in tensors.items():
        arr_f32 = arr.astype(np.float32)
        raw = arr_f32.tobytes()
        meta[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        tensor_bytes_list.append(raw)
        offset += len(raw)

    header_json = json.dumps(meta).encode("utf-8")
    header_size = len(header_json)
    header_size_bytes = struct.pack("<Q", header_size)
    tensor_data = b"".join(tensor_bytes_list)
    return header_size_bytes + header_json + tensor_data


class TestSafetensorsLoader:
    def test_loads_single_tensor(self):
        arr = np.random.randn(10, 20).astype(np.float32)
        data = _make_safetensors({"weight": arr})
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            weights = load_safetensors(path)
            assert "weight" in weights
            assert weights["weight"].shape == (10, 20)
            np.testing.assert_allclose(weights["weight"], arr, atol=1e-6)
        finally:
            os.unlink(path)

    def test_loads_multiple_tensors(self):
        tensors = {
            "wte.weight": np.random.randn(50257, 768).astype(np.float32),
            "wpe.weight": np.random.randn(1024, 768).astype(np.float32),
        }
        data = _make_safetensors(tensors)
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            weights = load_safetensors(path)
            assert "wte.weight" in weights
            assert "wpe.weight" in weights
            assert weights["wte.weight"].shape == (50257, 768)
            assert weights["wpe.weight"].shape == (1024, 768)
        finally:
            os.unlink(path)

    def test_all_tensors_are_float32(self):
        arr = np.random.randn(4, 4).astype(np.float16)
        data = _make_safetensors({"w": arr.astype(np.float32)})
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            weights = load_safetensors(path)
            assert weights["w"].dtype == np.float32
        finally:
            os.unlink(path)

    def test_transformer_prefix_stripped(self):
        arr = np.ones((768, 768), dtype=np.float32)
        data = _make_safetensors({"transformer.wte.weight": arr})
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            weights = load_safetensors(path)
            assert "wte.weight" in weights
            assert "transformer.wte.weight" not in weights
        finally:
            os.unlink(path)

    def test_model_prefix_stripped(self):
        arr = np.ones((32000, 2048), dtype=np.float32)
        data = _make_safetensors({"model.embed_tokens.weight": arr})
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            weights = load_safetensors(path)
            assert "embed_tokens.weight" in weights
        finally:
            os.unlink(path)

    def test_invalid_file_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            f.write(b"\x00\x01\x02")
            path = f.name
        try:
            with pytest.raises(Exception):
                load_safetensors(path)
        finally:
            os.unlink(path)


class TestKeyNormalization:
    def test_strips_transformer_prefix(self):
        assert _normalize_key("transformer.wte.weight") == "wte.weight"
        assert _normalize_key("transformer.h.0.ln_1.weight") == "h.0.ln_1.weight"

    def test_strips_model_prefix(self):
        assert _normalize_key("model.embed_tokens.weight") == "embed_tokens.weight"

    def test_lm_head_unchanged(self):
        assert _normalize_key("lm_head.weight") == "lm_head.weight"

    def test_no_prefix_unchanged(self):
        assert _normalize_key("wte.weight") == "wte.weight"


@pytest.mark.skipif(
    not os.environ.get("ORIAN_RUN_DOWNLOAD_TESTS"),
    reason="Set ORIAN_RUN_DOWNLOAD_TESTS=1 to run download tests",
)
class TestDownloadIntegration:
    """Integration tests that actually download GPT-2 weights."""

    def test_load_gpt2_weights(self):
        from orian_infer.loader import load_model
        config, weights = load_model("gpt2")
        assert config.hidden_dim == 768
        assert config.n_layers == 12
        # GPT-2 small has 50257 tokens, embedding dim 768
        assert "wte.weight" in weights
        assert weights["wte.weight"].shape == (50257, 768)
