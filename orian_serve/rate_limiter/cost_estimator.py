"""
cost_estimator.py — Estimates compute cost of an inference request.

Cost = prompt_tokens + max_tokens
This is the number of tokens the system must process for this request.
Longer prompts and larger generation budgets consume more bucket tokens.
"""

import re


class CostEstimator:
    """
    Estimates the token cost of an inference request.

    Uses a simple whitespace-based tokenizer for speed. For more accurate
    estimates, pass a real tokenizer function at construction time.

    Usage:
        estimator = CostEstimator()
        cost = estimator.estimate("Explain quantum physics", max_tokens=200)
        # cost = ~3 prompt tokens + 200 max_tokens = 203
    """

    def __init__(
        self,
        tokenizer_fn: "Callable[[str], list] | None" = None,
        tokens_per_char: float = 0.25,
    ) -> None:
        """
        Args:
            tokenizer_fn:   Optional real tokenizer function(text) → list[int]
                            If None, uses character-count approximation.
            tokens_per_char: Approximate tokens per character when using fallback
                             (GPT-4 averages ~0.25 tokens/char for English)
        """
        self._tokenizer_fn = tokenizer_fn
        self._tokens_per_char = tokens_per_char

    def estimate(self, prompt: str, max_tokens: int = 100) -> int:
        """
        Estimate total token cost for a request.

        Args:
            prompt:     Input prompt string
            max_tokens: Maximum generation tokens requested

        Returns:
            Estimated total token count (prompt_tokens + max_tokens)
        """
        prompt_tokens = self._count_prompt_tokens(prompt)
        return prompt_tokens + max_tokens

    def _count_prompt_tokens(self, prompt: str) -> int:
        """Count prompt tokens using real tokenizer or approximation."""
        if self._tokenizer_fn is not None:
            try:
                return len(self._tokenizer_fn(prompt))
            except Exception:
                pass
        # Fallback: approximate from character count
        return max(1, int(len(prompt) * self._tokens_per_char))

    def estimate_batch(
        self,
        prompts: list[str],
        max_tokens_list: list[int] | None = None,
    ) -> list[int]:
        """
        Estimate cost for a list of prompts.

        Args:
            prompts:         List of prompt strings
            max_tokens_list: List of max_tokens per prompt (or None for default 100)

        Returns:
            List of estimated costs
        """
        if max_tokens_list is None:
            max_tokens_list = [100] * len(prompts)
        return [
            self.estimate(p, mt)
            for p, mt in zip(prompts, max_tokens_list)
        ]
