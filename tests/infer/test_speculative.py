"""
test_speculative.py — Tests for speculative decoding components.

Tests the accept/reject logic with crafted inputs — no real model needed.
"""

import numpy as np
import pytest
from orian_infer.speculative.token_tree import accept_reject_step, TokenTree
from orian_infer.speculative.drafter import _log_softmax


def _make_log_probs(vocab_size: int, peak_token: int, peak_log_prob: float = -0.1) -> np.ndarray:
    """Create a log-prob array with a strong peak at peak_token."""
    lp = np.full(vocab_size, -10.0, dtype=np.float32)
    lp[peak_token] = peak_log_prob
    # Normalize
    log_z = np.log(np.exp(lp).sum())
    return lp - log_z


class MockVerifier:
    """Mock verifier for testing accept/reject logic."""

    def __init__(self, vocab_size: int = 100, accept_all: bool = True):
        self.vocab_size = vocab_size
        self.accept_all = accept_all
        self._correction_token = 42

    def verify(self, context_ids, draft_tokens, draft_log_probs):
        k = len(draft_tokens)
        if self.accept_all:
            accepted_mask = [True] * k
        else:
            # Accept first token only
            accepted_mask = [True] + [False] * (k - 1)
        verifier_log_probs = [
            _make_log_probs(self.vocab_size, t) for t in draft_tokens
        ]
        return accepted_mask, verifier_log_probs

    def sample_from_verifier(self, context_ids, rejection_position, draft_log_probs):
        return self._correction_token

    class engine:
        @staticmethod
        def get_logits(context):
            probs = np.zeros(100)
            probs[7] = 1.0  # Always pick token 7 as bonus
            return np.log(probs + 1e-10)[np.newaxis, :]

        @staticmethod
        def _eos_token_id():
            return 99


class TestLogSoftmax:
    def test_output_sums_to_one_in_prob_space(self):
        logits = np.array([1.0, 2.0, 3.0, 4.0])
        lp = _log_softmax(logits)
        assert abs(np.exp(lp).sum() - 1.0) < 1e-5

    def test_max_logit_has_max_prob(self):
        logits = np.array([1.0, 5.0, 2.0])
        lp = _log_softmax(logits)
        assert np.argmax(lp) == 1

    def test_numerically_stable(self):
        logits = np.array([1000.0, 1001.0, 999.0])
        lp = _log_softmax(logits)
        assert np.isfinite(lp).all()


class TestTokenTree:
    def test_acceptance_rate_zero_initially(self):
        tree = TokenTree()
        assert tree.acceptance_rate == 0.0

    def test_acceptance_rate(self):
        tree = TokenTree(total_draft_tokens=10, total_accepted_tokens=8)
        assert abs(tree.acceptance_rate - 0.8) < 1e-6

    def test_effective_speedup_at_full_acceptance(self):
        """If all K=4 drafts accepted + 1 bonus, speedup = (4+1)/1 = 5."""
        tree = TokenTree(total_draft_tokens=4, total_accepted_tokens=4, total_steps=1)
        assert abs(tree.effective_speedup - 5.0) < 1e-6

    def test_effective_speedup_no_acceptance(self):
        """If 0 accepted + 1 correction per step, speedup = 1."""
        tree = TokenTree(total_draft_tokens=4, total_accepted_tokens=0, total_steps=1)
        assert abs(tree.effective_speedup - 1.0) < 1e-6


class TestAcceptRejectStep:
    def test_all_accepted_returns_k_plus_one(self):
        """When all K drafts are accepted, we get K+1 tokens (K accepted + bonus)."""
        vocab_size = 100
        draft_tokens = [1, 2, 3, 4]
        draft_log_probs = [_make_log_probs(vocab_size, t) for t in draft_tokens]
        verifier = MockVerifier(vocab_size=vocab_size, accept_all=True)

        new_tokens, n_accepted = accept_reject_step(
            context_ids=[0],
            draft_tokens=draft_tokens,
            draft_log_probs=draft_log_probs,
            verifier=verifier,
        )
        assert n_accepted == 4
        assert len(new_tokens) == 5  # 4 accepted + 1 bonus

    def test_first_rejected_returns_correction(self):
        """When first token is rejected, we get 0 accepted + 1 correction."""
        vocab_size = 100
        draft_tokens = [1, 2, 3, 4]
        draft_log_probs = [_make_log_probs(vocab_size, t) for t in draft_tokens]
        verifier = MockVerifier(vocab_size=vocab_size, accept_all=False)

        new_tokens, n_accepted = accept_reject_step(
            context_ids=[0],
            draft_tokens=draft_tokens,
            draft_log_probs=draft_log_probs,
            verifier=verifier,
        )
        # First accepted (True), rest rejected — so 1 accepted + 1 correction
        assert len(new_tokens) == 2
        assert new_tokens[-1] == verifier._correction_token

    def test_n_accepted_in_range(self):
        vocab_size = 50
        draft_tokens = [5, 6, 7]
        draft_log_probs = [_make_log_probs(vocab_size, t) for t in draft_tokens]
        verifier = MockVerifier(vocab_size=vocab_size, accept_all=True)
        _, n_accepted = accept_reject_step([0], draft_tokens, draft_log_probs, verifier)
        assert 0 <= n_accepted <= len(draft_tokens)
