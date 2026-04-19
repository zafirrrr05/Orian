"""
calibration.py — Activation-based calibration for improved quantization scales.

Weight-only quantization uses the weight max values to compute scales.
Activation-aware calibration runs representative prompts through the model,
records the actual activation ranges at each layer, and uses those to
compute better scale values — improving accuracy at the same bit width.

This implements a simplified version of the GPTQ-style min-max calibration.
"""

import numpy as np
from typing import Callable


class ActivationRecorder:
    """
    Records the min/max activation values seen at each named hook point.

    Used during calibration to capture activation statistics without
    requiring a full forward pass implementation here.

    Usage:
        recorder = ActivationRecorder()
        # During forward pass, call:
        recorder.record("layer.0.attn", activations)
        # After calibration:
        ranges = recorder.get_ranges()
    """

    def __init__(self) -> None:
        self._min: dict[str, float] = {}
        self._max: dict[str, float] = {}
        self._count: dict[str, int] = {}

    def record(self, name: str, activation: np.ndarray) -> None:
        """
        Record the activation range for a named layer.

        Uses exponential moving average to accumulate across batches.

        Args:
            name:       Layer name (e.g., 'h.0.attn.c_attn')
            activation: Activation tensor (any shape)
        """
        batch_min = float(activation.min())
        batch_max = float(activation.max())

        if name not in self._min:
            self._min[name] = batch_min
            self._max[name] = batch_max
            self._count[name] = 1
        else:
            # Running min/max (not EMA — we want the true range)
            self._min[name] = min(self._min[name], batch_min)
            self._max[name] = max(self._max[name], batch_max)
            self._count[name] += 1

    def get_ranges(self) -> dict[str, tuple[float, float]]:
        """
        Return recorded (min, max) range per layer name.

        Returns:
            Dict mapping layer name → (min_val, max_val)
        """
        return {name: (self._min[name], self._max[name]) for name in self._min}

    def get_scale(self, name: str) -> float:
        """
        Compute quantization scale for a named layer based on recorded range.

        scale = max(abs(min), abs(max)) / 127

        Args:
            name: Layer name

        Returns:
            Scale factor for INT8 quantization
        """
        if name not in self._min:
            raise KeyError(f"No calibration data for layer '{name}'")
        abs_max = max(abs(self._min[name]), abs(self._max[name]))
        return abs_max / 127.0 if abs_max > 0 else 1.0

    def clear(self) -> None:
        """Clear all recorded activation data."""
        self._min.clear()
        self._max.clear()
        self._count.clear()

    @property
    def n_layers_recorded(self) -> int:
        return len(self._min)


def calibrate_model(
    weights: dict[str, np.ndarray],
    prompts: list[str],
    forward_fn: Callable[[np.ndarray], tuple[np.ndarray, dict[str, np.ndarray]]],
    tokenizer_encode: Callable[[str], list[int]],
    n_samples: int = 32,
) -> ActivationRecorder:
    """
    Run calibration prompts through the model to record activation ranges.

    The forward_fn should return (logits, activations_dict) where
    activations_dict maps layer names to their activation tensors.

    Args:
        weights:         Model weights dict (FP32)
        prompts:         List of calibration text prompts
        forward_fn:      Function(token_ids) → (logits, {layer_name: activation})
        tokenizer_encode: Function(text) → list[int]
        n_samples:       Maximum number of prompts to use

    Returns:
        ActivationRecorder with recorded ranges
    """
    recorder = ActivationRecorder()
    sample_prompts = prompts[:n_samples]

    for i, prompt in enumerate(sample_prompts):
        token_ids = tokenizer_encode(prompt)
        if not token_ids:
            continue

        token_arr = np.array(token_ids, dtype=np.int32)[np.newaxis, :]
        try:
            _, activations = forward_fn(token_arr)
            for layer_name, activation in activations.items():
                recorder.record(layer_name, activation)
        except Exception as e:
            print(f"[calibration] Warning: prompt {i} failed: {e}")
            continue

    print(
        f"[calibration] Recorded activation ranges for "
        f"{recorder.n_layers_recorded} layers from {len(sample_prompts)} prompts"
    )
    return recorder


# Standard calibration prompts for LLMs
DEFAULT_CALIBRATION_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "In the beginning was the Word, and the Word was with God.",
    "To be or not to be, that is the question.",
    "It was the best of times, it was the worst of times.",
    "All happy families are alike; each unhappy family is unhappy in its own way.",
    "Call me Ishmael. Some years ago—never mind how long precisely.",
    "The sky above the port was the color of television, tuned to a dead channel.",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
    "Many years later, as he faced the firing squad, Colonel Aureliano Buendía was to remember that distant afternoon when his father took him to discover ice.",
    "Happy families are all alike; every unhappy family is unhappy in its own way.",
    "Transformer models use self-attention to process sequences in parallel.",
    "The gradient of the loss with respect to the weights is computed via backpropagation.",
    "Machine learning systems can exhibit unexpected behaviors when deployed.",
    "The attention mechanism computes a weighted sum of value vectors.",
    "Neural networks are universal function approximators.",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
    "The capital of France is Paris. The capital of Germany is Berlin.",
    "In 1969, Neil Armstrong became the first human to walk on the Moon.",
    "The speed of light in vacuum is approximately 299,792,458 meters per second.",
    "Water molecules consist of two hydrogen atoms bonded to one oxygen atom.",
]
