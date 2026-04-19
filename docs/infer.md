# Orian Infer — Usage Guide

## Installation

```bash
pip install -e ".[infer]"
```

## Quickstart

```python
from orian_infer import Engine

engine = Engine(model="gpt2", quantize=True)
text = engine.generate("The meaning of life is", max_tokens=50)
print(text)
```

## Engine Options

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | str | `"gpt2"` | `"gpt2"`, `"gpt2-medium"`, or `"tinyllama"` |
| `quantize` | bool | `False` | Enable INT8 weight quantization (~4x memory reduction) |
| `speculative` | bool | `False` | Enable speculative decoding (1.5–2.5x speedup) |
| `memory_budget_gb` | float | `2.0` | KV cache memory budget in GB |
| `tile_size` | int | `64` | Flash attention tile size |

## Supported Models

| Model | Params | RAM (FP32) | RAM (INT8) | Notes |
|---|---|---|---|---|
| `gpt2` | 124M | ~500MB | ~135MB | Fast, great for testing |
| `gpt2-medium` | 355M | ~1.4GB | ~370MB | Better quality |
| `tinyllama` | 1.1B | ~4.4GB | ~1.1GB | Modern architecture, GQA + RoPE |

## Benchmark CLI

```bash
python -m orian_infer.bench --model gpt2 --compare huggingface
python -m orian_infer.bench --model gpt2 --quantize --n-prompts 10
python -m orian_infer.bench --model tinyllama --speculative
```
