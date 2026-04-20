"""
bpe.py — Byte-Pair Encoding tokenizer.

Implements encode (text → token IDs) and decode (token IDs → text)
using BPE merge rules loaded from a HuggingFace tokenizer.json.

No transformers dependency. Compatible with GPT-2 and TinyLlama vocabularies.

GPT-2 uses a byte-level BPE where each byte is mapped to a unicode character
via a fixed byte-to-unicode table. This avoids the need for <unk> tokens.
"""

import regex as re
from orian_infer.tokenizer.vocab import load_vocab_and_merges


def _bytes_to_unicode() -> dict[int, str]:
    """
    Returns a mapping from byte values (0-255) to unicode characters.
    GPT-2's byte-level BPE uses this table so every byte can be represented
    as a printable unicode character, avoiding <unk> tokens entirely.
    """
    # Printable ASCII range + extended latin
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer compatible with GPT-2 and TinyLlama.

    Usage:
        tokenizer = BPETokenizer("gpt2")
        ids = tokenizer.encode("Hello, world!")
        text = tokenizer.decode(ids)
        assert text == "Hello, world!"
    """

    def __init__(self, model_name: str) -> None:
        """
        Args:
            model_name: One of 'gpt2', 'gpt2-medium', 'tinyllama'
        """
        self.model_name = model_name
        vocab, merges = load_vocab_and_merges(model_name)

        self.encoder: dict[str, int] = vocab
        self.decoder: dict[int, str] = {v: k for k, v in vocab.items()}

        # Build merge priority lookup: (token_a, token_b) → rank (lower = higher priority)
        self.bpe_ranks: dict[tuple[str, str], int] = {
            merge: rank for rank, merge in enumerate(merges)
        }

        self.byte_encoder: dict[int, str] = _bytes_to_unicode()
        self.byte_decoder: dict[str, int] = {v: k for k, v in self.byte_encoder.items()}

        # GPT-2 splits on: contractions, punctuation, letters, numbers, whitespace
        self._pat = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d"
            r"|[^\r\n\p{L}\p{N}]?\p{L}+"
            r"|\p{N}{1,3}"
            r"| ?[^\s\p{L}\p{N}]+"
            r"[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            re.UNICODE,
        )
        # Fallback simple pattern if regex module not available
        self._simple_pat = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d"
            r"|[a-zA-Z]+"
            r"|\d+"
            r"| ?[^a-zA-Z\d\s]+"
            r"|\s+",
            re.UNICODE,
        )

        # Cache for BPE results per word
        self._cache: dict[str, list[str]] = {}

    def _get_pairs(self, word: tuple[str, ...]) -> set[tuple[str, str]]:
        """Return all adjacent symbol pairs in a word tuple."""
        return {(word[i], word[i + 1]) for i in range(len(word) - 1)}

    def _bpe(self, token: str) -> list[str]:
        """Apply BPE merges to a single pre-tokenized token string."""
        if token in self._cache:
            return self._cache[token]

        word = tuple(token)
        pairs = self._get_pairs(word)

        if not pairs:
            return [token]

        while True:
            # Find the highest-priority (lowest rank) merge available
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if best not in self.bpe_ranks:
                break

            first, second = best
            new_word: list[str] = []
            i = 0
            while i < len(word):
                # Find next occurrence of `first` in word
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if j < len(word) - 1 and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = self._get_pairs(word)

        result = list(word)
        self._cache[token] = result
        return result

    def _tokenize_text(self, text: str) -> list[str]:
        """Split text into pre-tokenization units using GPT-2's regex."""
        try:
            import regex
            pat = re.compile(
                r"'s|'t|'re|'ve|'m|'ll|'d"
                r"|[^\r\n\p{L}\p{N}]?\p{L}+"
                r"|\p{N}{1,3}"
                r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                regex.UNICODE,
            )
            return regex.findall(pat, text)
        except ImportError:
            return self._simple_pat.findall(text)

    def encode(self, text: str) -> list[int]:
        """
        Encode a string into a list of token IDs.

        Args:
            text: Input text string

        Returns:
            List of integer token IDs
        """
        token_ids: list[int] = []
        for word in self._tokenize_text(text):
            # Map each character byte to its unicode representation
            byte_encoded = "".join(self.byte_encoder[b] for b in word.encode("utf-8"))
            # Apply BPE merges
            bpe_tokens = self._bpe(byte_encoded)
            # Look up IDs
            for bpe_token in bpe_tokens:
                if bpe_token in self.encoder:
                    token_ids.append(self.encoder[bpe_token])
                # Unknown tokens are skipped (byte-level BPE should have no unknowns)
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """
        Decode a list of token IDs back into a string.

        Args:
            token_ids: List of integer token IDs

        Returns:
            Decoded text string
        """
        text = "".join(self.decoder.get(tid, "") for tid in token_ids)
        # Convert byte-level unicode back to actual bytes, then decode as UTF-8
        byte_array = bytes(
            self.byte_decoder[ch] for ch in text if ch in self.byte_decoder
        )
        return byte_array.decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        """Number of tokens in the vocabulary."""
        return len(self.encoder)
