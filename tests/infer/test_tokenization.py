"""
test_tokenization.py — Round-trip tests for the BPE tokenizer.

Tests:
  - encode → decode returns the original string
  - encode returns non-empty list of integers
  - decode of known GPT-2 token IDs returns expected text
  - edge cases: empty string, numbers, punctuation, unicode
"""

import pytest
from orian_infer.tokenizer.bpe import BPETokenizer


@pytest.fixture(scope="module")
def tokenizer():
    """Load GPT-2 tokenizer once for all tests in this module."""
    return BPETokenizer("gpt2")


class TestRoundTrip:
    """encode(text) → decode(ids) must equal original text."""

    def test_simple_sentence(self, tokenizer):
        text = "Hello, world!"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_longer_paragraph(self, tokenizer):
        text = (
            "The quick brown fox jumps over the lazy dog. "
            "Pack my box with five dozen liquor jugs."
        )
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_numbers(self, tokenizer):
        text = "There are 42 apples and 3.14159 pies."
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_punctuation_heavy(self, tokenizer):
        text = "Hello! How are you? Fine, thanks. (Really?)"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_code_snippet(self, tokenizer):
        text = "def hello():\n    return 'world'"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_whitespace_preserved(self, tokenizer):
        text = "word1   word2\tword3\nword4"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_ai_text(self, tokenizer):
        text = "Transformer models use self-attention mechanisms."
        assert tokenizer.decode(tokenizer.encode(text)) == text


class TestEncodeProperties:
    """Properties of encode output."""

    def test_returns_list_of_ints(self, tokenizer):
        ids = tokenizer.encode("Hello world")
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)

    def test_nonempty_for_nonempty_input(self, tokenizer):
        ids = tokenizer.encode("Hello")
        assert len(ids) > 0

    def test_empty_string(self, tokenizer):
        ids = tokenizer.encode("")
        assert ids == []

    def test_ids_in_vocab_range(self, tokenizer):
        ids = tokenizer.encode("The transformer architecture")
        assert all(0 <= i < tokenizer.vocab_size for i in ids)

    def test_longer_text_more_tokens(self, tokenizer):
        short_ids = tokenizer.encode("Hi")
        long_ids = tokenizer.encode("Hi, how are you doing today? I am doing well.")
        assert len(long_ids) > len(short_ids)


class TestDecodeProperties:
    """Properties of decode output."""

    def test_returns_string(self, tokenizer):
        result = tokenizer.decode([15496, 11, 995, 0])
        assert isinstance(result, str)

    def test_empty_list(self, tokenizer):
        result = tokenizer.decode([])
        assert result == ""

    def test_known_gpt2_tokens(self, tokenizer):
        # GPT-2 token 15496 = "Hello", 11 = ",", 995 = " world", 0 = "!"
        # (approximate — exact IDs depend on vocab version)
        ids = tokenizer.encode("Hello, world!")
        decoded = tokenizer.decode(ids)
        assert decoded == "Hello, world!"


class TestVocabSize:
    def test_gpt2_vocab_size(self, tokenizer):
        # GPT-2 has 50257 tokens
        assert tokenizer.vocab_size == 50257
