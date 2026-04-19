"""
verifier.py — Verifier for speculative decoding.

The verifier is the larger, accurate model. It scores all K draft tokens
in a single forward pass (parallel evaluation), then accepts or rejects
each draft token based on the probability ratio between verifier and drafter.

The key insight: evaluating K tokens in one forward pass costs roughly the
same as evaluating 1 token — so we get K tokens worth of work done.
"""

import numpy as np


class Verifier:
    """
    Wraps the main Engine as the verifier model.

    Takes a sequence with K draft tokens appended and runs one forward pass
    to score all draft positions simultaneously.

    Usage:
        verifier = Verifier(engine)
        accepted, verifier_probs = verifier.verify(context_ids, draft_tokens, draft_log_probs)
    """

    def __init__(self, engine: "Engine") -> None:
        """
        Args:
            engine: The main (larger) Engine instance to use as verifier
        """
        self.engine = engine

    def verify(
        self,
        context_ids: list[int],
        draft_tokens: list[int],
        draft_log_probs: list[np.ndarray],
    ) -> tuple[list[bool], list[np.ndarray]]:
        """
        Verify K draft tokens in a single forward pass.

        For each draft position i, computes the acceptance probability:
          p_accept[i] = min(1, verifier_prob[i] / drafter_prob[i])

        Accepts token i if a uniform random sample < p_accept[i].
        Stops at the first rejection.

        Args:
            context_ids:     Token IDs up to (not including) draft tokens
            draft_tokens:    K draft token IDs from the drafter
            draft_log_probs: K log-prob arrays from the drafter (vocab_size each)

        Returns:
            (accepted_mask, verifier_log_probs) where:
              accepted_mask:     list[bool] of length K, True = accepted
              verifier_log_probs: list of verifier log-prob arrays at each position
        """
        k = len(draft_tokens)
        if k == 0:
            return [], []

        # Build the full sequence: context + draft tokens
        full_sequence = context_ids + draft_tokens

        # Single forward pass over entire sequence
        logits = self.engine.get_logits(full_sequence)  # (full_len, vocab_size)

        # Verifier log-probs at each draft position
        # Position i in draft corresponds to logits at index (len(context) - 1 + i)
        context_len = len(context_ids)
        verifier_log_probs: list[np.ndarray] = []
        for i in range(k):
            # The logits at position (context_len - 1 + i) predict token at position
            # (context_len + i), which is draft_tokens[i]
            pos_logits = logits[context_len - 1 + i]
            verifier_log_probs.append(_log_softmax(pos_logits))

        # Accept/reject loop
        accepted_mask: list[bool] = []
        for i in range(k):
            draft_token = draft_tokens[i]
            v_log_p = verifier_log_probs[i][draft_token]
            d_log_p = draft_log_probs[i][draft_token]

            # Acceptance probability: min(1, p_verifier / p_drafter)
            log_ratio = v_log_p - d_log_p
            p_accept = min(1.0, float(np.exp(log_ratio)))
            u = float(np.random.uniform())

            if u < p_accept:
                accepted_mask.append(True)
            else:
                accepted_mask.append(False)
                # Stop at first rejection
                break

        # Pad with False for positions after first rejection
        while len(accepted_mask) < k:
            accepted_mask.append(False)

        return accepted_mask, verifier_log_probs

    def sample_from_verifier(
        self,
        context_ids: list[int],
        rejection_position: int,
        draft_log_probs: np.ndarray,
    ) -> int:
        """
        Sample a corrected token from the verifier at a rejection position.

        When the verifier rejects draft token i, we sample a new token from
        the adjusted distribution: max(0, p_verifier - p_drafter) / Z

        Args:
            context_ids:       Context before the rejected position
            rejection_position: Index in the draft where rejection occurred
            draft_log_probs:   Drafter log-probs at the rejected position

        Returns:
            Corrected token ID sampled from the adjusted distribution
        """
        logits = self.engine.get_logits(context_ids)[-1]
        v_log_probs = _log_softmax(logits)

        v_probs = np.exp(v_log_probs)
        d_probs = np.exp(draft_log_probs)

        # Adjusted distribution: max(0, p_v - p_d), renormalized
        adjusted = np.maximum(0.0, v_probs - d_probs)
        total = adjusted.sum()
        if total < 1e-10:
            # Fallback: sample from verifier distribution
            adjusted = v_probs

        adjusted = adjusted / adjusted.sum()
        return int(np.random.choice(len(adjusted), p=adjusted))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    return shifted - np.log(np.exp(shifted).sum())
