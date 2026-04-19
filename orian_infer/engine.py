"""
engine.py — Public Engine API for Orian Infer.

Assembles the full transformer forward pass:
  embedding → N × (LayerNorm + Attention + LayerNorm + FFN) → LM head

Supports:
  - GPT-2 small and medium (full MHA)
  - TinyLlama (GQA + RoPE)
  - INT8 quantization (via quantization package)
  - Speculative decoding (via speculative package)
  - KV caching for incremental decoding
"""

import numpy as np
from orian_infer.loader import load_model, ModelConfig
from orian_infer.tokenizer.bpe import BPETokenizer
from orian_infer.attention.flash_attention import flash_attention
from orian_infer.attention.mask import causal_mask, extend_mask_for_kv_cache
from orian_infer.attention.rope import apply_rope
from orian_infer.kv_cache.cache import KVCache
from orian_infer.kv_cache.memory_manager import MemoryManager
from orian_infer.quantization.quantizer import quantize_model_weights
from orian_infer.quantization.dequant import linear


class Engine:
    """
    CPU-only inference engine for GPT-2 and TinyLlama.

    Quickstart:
        engine = Engine(model="gpt2", quantize=True)
        text = engine.generate("The meaning of life is", max_tokens=50)
        print(text)
    """

    def __init__(
        self,
        model: str = "gpt2",
        quantize: bool = False,
        speculative: bool = False,
        memory_budget_gb: float = 2.0,
        tile_size: int = 64,
    ) -> None:
        """
        Args:
            model:             Model name: 'gpt2', 'gpt2-medium', 'tinyllama'
            quantize:          If True, quantize weights to INT8
            speculative:       If True, use speculative decoding (requires
                               a draft model; uses gpt2 as draft for gpt2-medium/tinyllama)
            memory_budget_gb:  KV cache memory budget in gigabytes
            tile_size:         Flash attention tile size
        """
        self.model_name = model
        self.quantize = quantize
        self.use_speculative = speculative
        self.tile_size = tile_size

        print(f"[orian] Loading model '{model}'...")
        self.config, weights = load_model(model)

        if quantize:
            print("[orian] Quantizing weights to INT8...")
            self.weights = quantize_model_weights(weights)
        else:
            self.weights = weights

        tokenizer_name = "tinyllama" if "tinyllama" in model.lower() else model
        self.tokenizer = BPETokenizer(tokenizer_name)

        self.memory_manager = MemoryManager(
            budget_bytes=int(memory_budget_gb * 1024 ** 3)
        )

        if speculative:
            from orian_infer.speculative.drafter import Drafter
            from orian_infer.speculative.verifier import Verifier
            from orian_infer.speculative.token_tree import TokenTree
            self._drafter = Drafter(draft_model_name="gpt2")
            self._verifier = Verifier(self)
            self._token_tree = TokenTree()

        print(f"[orian] Engine ready. vocab_size={self.config.vocab_size}, "
              f"layers={self.config.n_layers}, hidden={self.config.hidden_dim}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 0,
        greedy: bool = True,
    ) -> str:
        """
        Generate text continuation for a prompt.

        Args:
            prompt:     Input text
            max_tokens: Maximum new tokens to generate
            temperature: Sampling temperature (ignored if greedy=True)
            top_k:      Top-K sampling (0 = disabled)
            greedy:     If True, use argmax decoding (fastest, deterministic)

        Returns:
            Generated text (not including the original prompt)
        """
        token_ids = self.tokenizer.encode(prompt)
        if not token_ids:
            return ""

        if self.use_speculative:
            generated = self._generate_speculative(token_ids, max_tokens)
        else:
            generated = self._generate_greedy(
                token_ids, max_tokens, temperature, top_k, greedy
            )

        return self.tokenizer.decode(generated)

    def forward(
        self,
        token_ids: np.ndarray,
        kv_cache: KVCache | None = None,
        past_len: int = 0,
    ) -> tuple[np.ndarray, KVCache]:
        """
        Run a full forward pass and return logits + updated KV cache.

        Args:
            token_ids: Integer array of shape (batch, seq_len)
            kv_cache:  Optional existing KV cache for incremental decoding
            past_len:  Number of tokens already in the KV cache

        Returns:
            (logits, kv_cache) where logits has shape (batch, seq_len, vocab_size)
        """
        if kv_cache is None:
            kv_cache = KVCache(n_layers=self.config.n_layers)

        cfg = self.config
        batch, seq_len = token_ids.shape

        # ── Embeddings ──────────────────────────────────────────────────────
        wte = self.weights.get("wte.weight")
        if wte is None:
            wte = self.weights.get("embed_tokens.weight")
        x = _get_rows(wte, token_ids)  # (batch, seq_len, hidden_dim)

        if cfg.model_type == "gpt2":
            wpe = self.weights["wpe.weight"]
            pos_ids = np.arange(past_len, past_len + seq_len)
            x = x + wpe[pos_ids][np.newaxis, :, :]

        # ── Transformer layers ──────────────────────────────────────────────
        for layer_idx in range(cfg.n_layers):
            x, kv_cache = self._transformer_block(
                x, layer_idx, kv_cache, past_len, seq_len, batch
            )
            self.memory_manager.evict_if_needed(kv_cache)

        # ── Final LayerNorm ─────────────────────────────────────────────────
        x = self._layer_norm(x, layer="final")

        # ── LM Head ────────────────────────────────────────────────────────
        lm_head = self.weights.get("lm_head.weight", self.weights.get("wte.weight"))
        logits = x @ _to_fp32(lm_head).T  # (batch, seq_len, vocab_size)

        return logits, kv_cache

    # ── Internal: transformer block ────────────────────────────────────────────

    def _transformer_block(
        self,
        x: np.ndarray,
        layer_idx: int,
        kv_cache: KVCache,
        past_len: int,
        seq_len: int,
        batch: int,
    ) -> tuple[np.ndarray, KVCache]:
        cfg = self.config
        prefix = f"h.{layer_idx}" if cfg.model_type == "gpt2" else f"layers.{layer_idx}"

        # ── Pre-attention LayerNorm ─────────────────────────────────────────
        if cfg.model_type == "gpt2":
            x_norm = self._layer_norm(x, layer=f"{prefix}.ln_1")
        else:
            x_norm = self._rms_norm(x, layer=f"{prefix}.input_layernorm")

        # ── Self-Attention ──────────────────────────────────────────────────
        attn_out = self._attention(x_norm, layer_idx, prefix, kv_cache, past_len, batch, seq_len)
        x = x + attn_out

        # ── Pre-FFN LayerNorm ───────────────────────────────────────────────
        if cfg.model_type == "gpt2":
            x_norm2 = self._layer_norm(x, layer=f"{prefix}.ln_2")
        else:
            x_norm2 = self._rms_norm(x, layer=f"{prefix}.post_attention_layernorm")

        # ── Feed-Forward ────────────────────────────────────────────────────
        ffn_out = self._ffn(x_norm2, prefix)
        x = x + ffn_out

        return x, kv_cache

    def _attention(
        self,
        x: np.ndarray,
        layer_idx: int,
        prefix: str,
        kv_cache: KVCache,
        past_len: int,
        batch: int,
        seq_len: int,
    ) -> np.ndarray:
        cfg = self.config

        if cfg.model_type == "gpt2":
            return self._gpt2_attention(x, layer_idx, prefix, kv_cache, past_len, batch, seq_len)
        else:
            return self._llama_attention(x, layer_idx, prefix, kv_cache, past_len, batch, seq_len)

    def _gpt2_attention(self, x, layer_idx, prefix, kv_cache, past_len, batch, seq_len):
        cfg = self.config
        # GPT-2 uses a combined QKV projection
        c_attn_w = self.weights[f"{prefix}.attn.c_attn.weight"]
        c_attn_b = self.weights.get(f"{prefix}.attn.c_attn.bias")
        qkv = linear(x, c_attn_w, c_attn_b)  # (batch, seq, 3*hidden)

        q, k, v = np.split(qkv, 3, axis=-1)

        # Reshape to (batch, n_heads, seq, head_dim)
        q = _split_heads(q, cfg.n_heads)
        k = _split_heads(k, cfg.n_heads)
        v = _split_heads(v, cfg.n_heads)

        # Update KV cache
        kv_cache.update(layer_idx, k, v)
        k_full, v_full = kv_cache.get(layer_idx)

        # Causal mask over full sequence
        total_len = past_len + seq_len
        mask = extend_mask_for_kv_cache(past_len, seq_len)

        attn_out = flash_attention(q, k_full, v_full, mask=mask, tile_size=self.tile_size)
        attn_out = _merge_heads(attn_out)  # (batch, seq, hidden)

        # Output projection
        c_proj_w = self.weights[f"{prefix}.attn.c_proj.weight"]
        c_proj_b = self.weights.get(f"{prefix}.attn.c_proj.bias")
        return linear(attn_out, c_proj_w, c_proj_b)

    def _llama_attention(self, x, layer_idx, prefix, kv_cache, past_len, batch, seq_len):
        cfg = self.config
        q_w = self.weights[f"{prefix}.self_attn.q_proj.weight"]
        k_w = self.weights[f"{prefix}.self_attn.k_proj.weight"]
        v_w = self.weights[f"{prefix}.self_attn.v_proj.weight"]
        o_w = self.weights[f"{prefix}.self_attn.o_proj.weight"]

        q = linear(x, q_w)
        k = linear(x, k_w)
        v = linear(x, v_w)

        q = q.reshape(batch, seq_len, cfg.n_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, seq_len, cfg.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, seq_len, cfg.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)

        pos_ids = np.arange(past_len, past_len + seq_len)
        q, k = apply_rope(q, k, pos_ids, theta=cfg.rope_theta)

        kv_cache.update(layer_idx, k, v)
        k_full, v_full = kv_cache.get(layer_idx)

        mask = extend_mask_for_kv_cache(past_len, seq_len)
        attn_out = flash_attention(q, k_full, v_full, mask=mask, tile_size=self.tile_size)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, cfg.hidden_dim)

        return linear(attn_out, o_w)

    def _ffn(self, x: np.ndarray, prefix: str) -> np.ndarray:
        cfg = self.config
        if cfg.model_type == "gpt2":
            w1 = self.weights[f"{prefix}.mlp.c_fc.weight"]
            b1 = self.weights.get(f"{prefix}.mlp.c_fc.bias")
            w2 = self.weights[f"{prefix}.mlp.c_proj.weight"]
            b2 = self.weights.get(f"{prefix}.mlp.c_proj.bias")
            h = linear(x, w1, b1)
            h = _gelu(h)
            return linear(h, w2, b2)
        else:
            gate_w = self.weights[f"{prefix}.mlp.gate_proj.weight"]
            up_w = self.weights[f"{prefix}.mlp.up_proj.weight"]
            down_w = self.weights[f"{prefix}.mlp.down_proj.weight"]
            gate = _silu(linear(x, gate_w))
            up = linear(x, up_w)
            return linear(gate * up, down_w)

    def _layer_norm(self, x: np.ndarray, layer: str) -> np.ndarray:
        cfg = self.config
        if layer == "final":
            if cfg.model_type == "gpt2":
                w = self.weights["ln_f.weight"]
                b = self.weights.get("ln_f.bias")
            else:
                w = self.weights["norm.weight"]
                b = None
        else:
            w = self.weights[f"{layer}.weight"]
            b = self.weights.get(f"{layer}.bias")

        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + cfg.layer_norm_epsilon)
        out = x_norm * _to_fp32(w)
        if b is not None:
            out = out + _to_fp32(b)
        return out

    def _rms_norm(self, x: np.ndarray, layer: str) -> np.ndarray:
        cfg = self.config
        w = _to_fp32(self.weights[f"{layer}.weight"])
        rms = np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + cfg.layer_norm_epsilon)
        return (x / rms) * w

    # ── Decoding ───────────────────────────────────────────────────────────────

    def _generate_greedy(
        self,
        token_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_k: int,
        greedy: bool,
    ) -> list[int]:
        kv_cache = KVCache(n_layers=self.config.n_layers)
        generated = []

        # Prefill: process all prompt tokens at once
        ids = np.array(token_ids, dtype=np.int32)[np.newaxis, :]
        logits, kv_cache = self.forward(ids, kv_cache=kv_cache, past_len=0)

        for _ in range(max_tokens):
            last_logits = logits[0, -1, :]  # (vocab_size,)
            next_token = self._sample(last_logits, temperature, top_k, greedy)
            generated.append(int(next_token))

            if next_token == self._eos_token_id():
                break

            # Decode: one token at a time with KV cache
            past_len = len(token_ids) + len(generated) - 1
            new_ids = np.array([[next_token]], dtype=np.int32)
            logits, kv_cache = self.forward(new_ids, kv_cache=kv_cache, past_len=past_len)

        return generated

    def _generate_speculative(self, token_ids: list[int], max_tokens: int) -> list[int]:
        from orian_infer.speculative.token_tree import run_speculative_loop
        return run_speculative_loop(
            verifier_engine=self,
            drafter=self._drafter,
            token_ids=token_ids,
            max_tokens=max_tokens,
            k=4,
        )

    def _sample(
        self,
        logits: np.ndarray,
        temperature: float,
        top_k: int,
        greedy: bool,
    ) -> int:
        if greedy:
            return int(np.argmax(logits))

        logits = logits / max(temperature, 1e-8)

        if top_k > 0:
            top_indices = np.argpartition(logits, -top_k)[-top_k:]
            mask = np.full_like(logits, float("-inf"))
            mask[top_indices] = logits[top_indices]
            logits = mask

        logits = logits - logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return int(np.random.choice(len(probs), p=probs))

    def _eos_token_id(self) -> int:
        if self.config.model_type == "gpt2":
            return 50256  # GPT-2 EOS
        return 2  # LLaMA EOS

    def get_logits(self, token_ids: list[int]) -> np.ndarray:
        """Return logits for a token sequence without caching. Used by speculative decoding."""
        ids = np.array(token_ids, dtype=np.int32)[np.newaxis, :]
        logits, _ = self.forward(ids)
        return logits[0]  # (seq_len, vocab_size)


# ── Utility functions ──────────────────────────────────────────────────────────

def _get_rows(embedding: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Embedding lookup: embedding[indices]."""
    w = _to_fp32(embedding)
    return w[indices]


def _to_fp32(x) -> np.ndarray:
    """Convert QuantizedWeight or ndarray to float32 ndarray."""
    from orian_infer.quantization.quantizer import QuantizedWeight
    from orian_infer.quantization.dequant import dequantize
    if isinstance(x, QuantizedWeight):
        return dequantize(x)
    return np.asarray(x, dtype=np.float32)


def _split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    """(batch, seq, hidden) → (batch, n_heads, seq, head_dim)"""
    batch, seq, hidden = x.shape
    head_dim = hidden // n_heads
    x = x.reshape(batch, seq, n_heads, head_dim)
    return x.transpose(0, 2, 1, 3)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    """(batch, n_heads, seq, head_dim) → (batch, seq, hidden)"""
    batch, n_heads, seq, head_dim = x.shape
    x = x.transpose(0, 2, 1, 3)
    return x.reshape(batch, seq, n_heads * head_dim)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Gaussian Error Linear Unit activation."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def _silu(x: np.ndarray) -> np.ndarray:
    """Sigmoid Linear Unit (SwiGLU) activation used by TinyLlama."""
    return x * (1.0 / (1.0 + np.exp(-x)))
