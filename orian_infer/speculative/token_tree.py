"""
token_tree.py — Token tree management for speculative decoding.

Manages the accept/reject loop and assembles the final generated sequence
from a mix of accepted draft tokens and verifier-sampled corrections.

Also contains run_speculative_loop(), the top-level entry point called
by Engine when speculative=True.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class TokenTree:
    """
    Tracks statistics for the speculative decoding process.

    Attributes:
        total_draft_tokens:    Total tokens proposed by drafter
        total_accepted_tokens: Total tokens accepted by verifier
        total_steps:           Total speculative decoding steps
    """
    total_draft_tokens: int = 0
    total_accepted_tokens: int = 0
    total_steps: int = 0

    @property
    def acceptance_rate(self) -> float:
        """Fraction of draft tokens accepted by the verifier."""
        if self.total_draft_tokens == 0:
            return 0.0
        return self.total_accepted_tokens / self.total_draft_tokens

    @property
    def effective_speedup(self) -> float:
        """
        Effective speedup vs greedy decoding.

        Each speculative step generates (accepted + 1) tokens using the
        cost of ~1 verifier forward pass. The +1 accounts for the
        verifier's correction token when it rejects.
        """
        if self.total_steps == 0:
            return 1.0
        tokens_per_step = (self.total_accepted_tokens + self.total_steps) / self.total_steps
        return tokens_per_step


def accept_reject_step(
    context_ids: list[int],
    draft_tokens: list[int],
    draft_log_probs: list[np.ndarray],
    verifier: "Verifier",
) -> tuple[list[int], int]:
    """
    Run one accept/reject step and return accepted tokens + a correction token.

    Algorithm:
      1. Verifier evaluates all K draft tokens in one forward pass
      2. For each draft token, compute acceptance probability
      3. Accept greedily until first rejection
      4. At rejection: sample corrected token from adjusted verifier distribution
      5. Return all accepted tokens + 1 correction token

    Args:
        context_ids:     Current context (prompt + previously generated tokens)
        draft_tokens:    K candidate tokens from drafter
        draft_log_probs: K log-prob arrays from drafter (each shape vocab_size)
        verifier:        Verifier instance

    Returns:
        (new_tokens, n_accepted) where new_tokens includes accepted + correction
    """
    accepted_mask, verifier_log_probs = verifier.verify(
        context_ids, draft_tokens, draft_log_probs
    )

    n_accepted = sum(accepted_mask)
    new_tokens: list[int] = list(np.array(draft_tokens)[accepted_mask[:n_accepted]])

    # At the rejection point (or after all accepted), sample from verifier
    if n_accepted < len(draft_tokens):
        # Rejection occurred at position n_accepted
        rejection_context = context_ids + draft_tokens[:n_accepted]
        correction_token = verifier.sample_from_verifier(
            context_ids=rejection_context,
            rejection_position=n_accepted,
            draft_log_probs=draft_log_probs[n_accepted],
        )
        new_tokens.append(correction_token)
    else:
        # All accepted — verifier samples one bonus token from the last position
        bonus_context = context_ids + draft_tokens
        bonus_logits = verifier.engine.get_logits(bonus_context)[-1]
        bonus_token = int(np.argmax(bonus_logits))
        new_tokens.append(bonus_token)

    return new_tokens, n_accepted


def run_speculative_loop(
    verifier_engine: "Engine",
    drafter: "Drafter",
    token_ids: list[int],
    max_tokens: int = 100,
    k: int = 4,
) -> list[int]:
    """
    Top-level speculative decoding generation loop.

    Runs speculative decoding until max_tokens are generated or EOS is hit.

    Args:
        verifier_engine: The main (large) Engine used as verifier
        drafter:         Drafter wrapping the small draft model
        token_ids:       Prompt token IDs
        max_tokens:      Maximum new tokens to generate
        k:               Draft tokens per step

    Returns:
        List of generated token IDs (not including prompt)
    """
    from orian_infer.speculative.verifier import Verifier

    verifier = Verifier(verifier_engine)
    tree = TokenTree()

    context = list(token_ids)
    generated: list[int] = []
    eos_id = verifier_engine._eos_token_id()

    while len(generated) < max_tokens:
        remaining = max_tokens - len(generated)
        draft_k = min(k, remaining)

        # Draft K tokens
        draft_tokens, draft_log_probs = drafter.draft(context, k=draft_k)
        tree.total_draft_tokens += len(draft_tokens)

        # Accept/reject step
        new_tokens, n_accepted = accept_reject_step(
            context, draft_tokens, draft_log_probs, verifier
        )

        tree.total_accepted_tokens += n_accepted
        tree.total_steps += 1

        # Collect new tokens, stopping at EOS
        for tok in new_tokens:
            if tok == eos_id:
                return generated
            generated.append(tok)
            context.append(tok)
            if len(generated) >= max_tokens:
                break

    return generated
