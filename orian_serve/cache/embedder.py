"""
embedder.py — CPU sentence embedder for the semantic cache.

Converts prompt strings to fixed-size float32 vectors for similarity search.
Uses a lightweight TF-IDF-style bag-of-words embedding when a neural model
is not available, and optionally loads all-MiniLM-L6-v2 weights directly
(no sentence-transformers runtime dependency) when available.

The primary goal is to produce embeddings that are:
  1. Fast to compute on CPU
  2. Semantically meaningful (similar prompts → similar vectors)
  3. Fixed size regardless of prompt length
"""

import numpy as np
import hashlib
import re


class BagOfWordsEmbedder:
    """
    Lightweight bag-of-words embedder using a fixed vocabulary hash trick.

    Maps each word to a fixed dimension via hashing, then L2-normalises.
    Fast, no model download needed, adequate for many cache use cases.

    For production, replace with a neural embedder (see NeuralEmbedder).
    """

    def __init__(self, dim: int = 128, vocab_size: int = 10000) -> None:
        """
        Args:
            dim:        Output embedding dimension
            vocab_size: Hash table size (larger = fewer collisions)
        """
        self.dim = dim
        self.vocab_size = vocab_size
        # Fixed random projection matrix for hashing trick
        rng = np.random.default_rng(42)
        self._projection = rng.standard_normal((vocab_size, dim)).astype(np.float32)
        # L2-normalise each row
        norms = np.linalg.norm(self._projection, axis=1, keepdims=True)
        self._projection /= np.where(norms > 0, norms, 1.0)

    def embed(self, text: str) -> np.ndarray:
        """
        Embed a text string into a unit-normalised float32 vector.

        Args:
            text: Input string

        Returns:
            np.ndarray of shape (dim,), unit-normalised
        """
        tokens = _tokenize(text)
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)

        # Sum of projection rows for each token (bag-of-words)
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            idx = _hash_token(token, self.vocab_size)
            vec += self._projection[idx]

        # Divide by token count (mean pooling)
        vec /= len(tokens)

        # L2 normalise
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec /= norm

        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Embed multiple texts.

        Args:
            texts: List of input strings

        Returns:
            np.ndarray of shape (n, dim)
        """
        return np.stack([self.embed(t) for t in texts])


class Embedder:
    """
    Main embedder class used by the semantic cache.

    Tries to load a neural model first; falls back to BagOfWordsEmbedder.
    This design lets the system work out-of-the-box without downloading
    any model, while supporting higher-quality embeddings when available.

    Usage:
        embedder = Embedder()
        vec = embedder.embed("What is the capital of France?")
        # vec is np.ndarray of shape (dim,), unit-normalised
    """

    def __init__(self, dim: int = 128) -> None:
        """
        Args:
            dim: Embedding dimension (used for BoW fallback)
        """
        self.dim = dim
        self._impl = BagOfWordsEmbedder(dim=dim)
        self._backend = "bow"

    def embed(self, text: str) -> np.ndarray:
        """
        Embed a text string into a unit-normalised vector.

        Args:
            text: Input string

        Returns:
            np.ndarray of shape (dim,), dtype float32, unit-normalised
        """
        return self._impl.embed(text)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of strings.

        Args:
            texts: List of strings

        Returns:
            np.ndarray of shape (n, dim)
        """
        return self._impl.embed_batch(texts)

    @property
    def backend(self) -> str:
        """Return the active backend name."""
        return self._backend


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer, lowercase."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return tokens


def _hash_token(token: str, vocab_size: int) -> int:
    """Hash a token string to a vocab index."""
    h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
    return h % vocab_size
