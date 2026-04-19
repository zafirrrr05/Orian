# Orian Serve — Usage Guide

## Installation

```bash
pip install -e ".[serve]"
```

## Library Mode (FastAPI middleware)

```python
from orian_serve import LLMGate
from orian_infer import Engine
from fastapi import FastAPI

app = FastAPI()
engine = Engine(model="gpt2", quantize=True)
gate = LLMGate(backend=engine, cache_threshold=0.92)

app.add_middleware(gate.as_middleware())
```

## Proxy Mode (standalone server)

```bash
# Via Docker
docker-compose -f examples/docker/docker-compose.yml up

# Directly
uvicorn orian_serve.proxy.server:app --port 8080
```

Then use any OpenAI client:
```python
import openai
client = openai.OpenAI(base_url="http://localhost:8080/v1", api_key="none")
response = client.chat.completions.create(
    model="gpt2",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## LLMGate Options

| Parameter | Default | Description |
|---|---|---|
| `backend` | required | Engine instance or upstream URL |
| `cache_threshold` | `0.92` | Cosine similarity threshold for L2 cache |
| `cache_max_size` | `5000` | Max entries in semantic cache |
| `cache_ttl_seconds` | `3600` | Cache entry TTL |
| `rate_limit_capacity` | `100.0` | Token bucket capacity |
| `rate_limit_refill` | `10.0` | Refill rate (tokens/sec) |
| `drift_monitoring` | `True` | Enable background drift detection |
| `start_system_monitor` | `True` | Enable adaptive rate limiting |

## Cache Warming

```python
from orian_serve.cache.warmer import CacheWarmer

warmer = CacheWarmer()
warmer.warm_from_file("seed_prompts.txt", gate._l1, gate._l2,
                      backend_fn=lambda p: engine.generate(p))
```

## Metrics

```python
metrics = gate.metrics()
print(f"L1 hit rate: {metrics['cache']['l1']['hit_rate']:.1%}")
print(f"L2 hit rate: {metrics['cache']['l2']['hit_rate']:.1%}")
print(f"CPU:         {metrics['system']['cpu_pct']:.0f}%")
print(f"Drift:       {metrics['drift_status']}")
```
