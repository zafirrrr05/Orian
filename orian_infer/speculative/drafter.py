"""
drafter.py — Draft model for speculative decoding.

The drafter is a small, fast model (GPT-2 small) that proposes K tokens
ahead of the verifier. Because the draft model is cheap, proposing K tokens
costs roughly the same as 1 verifier step — so if the verifier accepts most
draft tokens, we get up to K× speedup.

Reference: "Fast Inference from Transformers via Speculative Decoding"
           Leviathan et al., 2023 — https://arxiv.org/abs/2211.17192
"""

import numpy as np


class Drafter:
    """
    Wraps a small Engine as the draft model.

    Generates K candidate tokens autoregressively from a prompt,
    returning both the token IDs and their log-probabilities.

    Usage:
        drafter = Drafter(draft_model_name="gpt2")
        tokens, log_probs = drafter.draft(prompt_ids, k=4)
    """

    def __init__(self, draft_model_name: str = "gpt2") -> None:
        """
        Args:
            draft_model_name: Name of the small model to use as drafter.
                              Must be smaller/faster than the verifier.
        """
        self.model_name = draft_model_name
        self._engine: "Engine | None" = None

    def _get_engine(self) -> "Engine":
        """Lazy-load the draft engine on first use."""
        if self._engine is None:
            from orian_infer.engine import Engine
            self._engine = Engine(model=self.model_name, quantize=False)
        return self._engine

    def draft(
        self,
        token_ids: list[int],
        k: int = 4,
    ) -> tuple[list[int], list[np.ndarray]]:
        """
        Generate K draft tokens autoregressively.

        Args:
            token_ids: Current context (prompt + previously accepted tokens)
            k:         Number of draft tokens to generate

        Returns:
            (draft_tokens, draft_log_probs) where:
              draft_tokens:    list of k token IDs
              draft_log_probs: list of k log-probability arrays, each shape (vocab_size,)
        """
        engine = self._get_engine()
        import numpy as np

        draft_tokens: list[int] = []
        draft_log_probs: list[np.ndarray] = []

        context = list(token_ids)

        for _ in range(k):
            logits = engine.get_logits(context)  # (seq_len, vocab_size)
            last_logits = logits[-1]              # (vocab_size,)
            log_probs = _log_softmax(last_logits)

            # Greedy draft token
            next_token = int(np.argmax(last_logits))
            draft_tokens.append(next_token)
            draft_log_probs.append(log_probs)
            context.append(next_token)

        return draft_tokens, draft_log_probs

    def draft_with_sampling(
        self,
        token_ids: list[int],
        k: int = 4,
        temperature: float = 1.0,
    ) -> tuple[list[int], list[np.ndarray]]:
        """
        Generate K draft tokens with temperature sampling.

        Sampling (instead of greedy) can improve acceptance rate when the
        verifier also samples. For greedy verifiers, greedy drafting is better.

        Args:
            token_ids:   Context token IDs
            k:           Number of draft tokens
            temperature: Sampling temperature

        Returns:
            (draft_tokens, draft_log_probs)
        """
        engine = self._get_engine()
        import numpy as np

        draft_tokens: list[int] = []
        draft_log_probs: list[np.ndarray] = []
        context = list(token_ids)

        for _ in range(k):
            logits = engine.get_logits(context)[-1]
            log_probs = _log_softmax(logits / max(temperature, 1e-8))
            probs = np.exp(log_probs)
            probs /= probs.sum()
            next_token = int(np.random.choice(len(probs), p=probs))
            draft_tokens.append(next_token)
            draft_log_probs.append(log_probs)
            context.append(next_token)

        return draft_tokens, draft_log_probs


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax."""
    shifted = logits - logits.max()
    return shifted - np.log(np.exp(shifted).sum())
