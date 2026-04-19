"""
budget.py — Per-batch token budget enforcement.

Prevents a single batch from consuming more RAM than available by
capping the total number of tokens (prompt + generation) across
all requests in a batch.

Token budget = sum(prompt_tokens + max_tokens) for all requests in batch.
"""

import numpy as np
from orian_infer.batching.queue import InferenceRequest


class BatchBudget:
    """
    Enforces a maximum token budget per batch.

    Usage:
        budget = BatchBudget(max_tokens=4096)
        accepted, rejected = budget.filter(requests, tokenizer_encode)
    """

    def __init__(self, max_tokens: int = 4096) -> None:
        """
        Args:
            max_tokens: Maximum total tokens (prompt + generation) per batch
        """
        self.max_tokens = max_tokens

    def filter(
        self,
        requests: list[InferenceRequest],
        tokenizer_encode: "Callable[[str], list[int]]",
    ) -> tuple[list[InferenceRequest], list[InferenceRequest]]:
        """
        Split requests into accepted (within budget) and rejected (over budget).

        Requests are considered in order — earlier requests have priority.
        A request is rejected if adding it would exceed max_tokens.

        Args:
            requests:         List of InferenceRequest
            tokenizer_encode: Function(text) → list[int]

        Returns:
            (accepted, rejected) lists
        """
        accepted: list[InferenceRequest] = []
        rejected: list[InferenceRequest] = []
        total = 0

        for req in requests:
            prompt_tokens = len(tokenizer_encode(req.prompt))
            cost = prompt_tokens + req.max_tokens
            if total + cost <= self.max_tokens:
                accepted.append(req)
                total += cost
            else:
                rejected.append(req)

        return accepted, rejected

    def estimate_cost(
        self,
        requests: list[InferenceRequest],
        tokenizer_encode: "Callable[[str], list[int]]",
    ) -> int:
        """
        Estimate total token cost for a list of requests.

        Args:
            requests:         List of InferenceRequest
            tokenizer_encode: Function(text) → list[int]

        Returns:
            Total estimated token count
        """
        total = 0
        for req in requests:
            prompt_tokens = len(tokenizer_encode(req.prompt))
            total += prompt_tokens + req.max_tokens
        return total

    def pad_sequences(
        self,
        sequences: list[list[int]],
        pad_token_id: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Pad variable-length token sequences to the same length.

        Args:
            sequences:    List of token ID lists (variable length)
            pad_token_id: Token ID to use for padding

        Returns:
            (padded, attention_mask) both shape (batch, max_len)
            attention_mask: 1 for real tokens, 0 for padding
        """
        max_len = max(len(s) for s in sequences) if sequences else 0
        batch = len(sequences)
        padded = np.full((batch, max_len), pad_token_id, dtype=np.int32)
        mask = np.zeros((batch, max_len), dtype=np.int32)

        for i, seq in enumerate(sequences):
            padded[i, : len(seq)] = seq
            mask[i, : len(seq)] = 1

        return padded, mask
