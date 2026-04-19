"""
server.py — FastAPI proxy server exposing an OpenAI-compatible API.

Run with: uvicorn orian_serve.proxy.server:app --port 8080
Or via Docker: docker run orian-serve --port 8080
"""

from fastapi import FastAPI, HTTPException
from orian_serve.proxy.openai_compat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    build_response,
)
from orian_serve.proxy.router import Router

app = FastAPI(
    title="ORIAN Serve",
    description="Optimized Resource-aware Inference & Adaptive Networking — LLM gateway",
    version="0.1.0",
)

# Global gate — set up at startup
_gate = None


def configure(gate: "LLMGate") -> None:
    """Configure the global LLMGate instance used by the server."""
    global _gate
    _gate = gate


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "orian-serve"}


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
    """OpenAI-compatible chat completions endpoint."""
    global _gate

    if _gate is None:
        raise HTTPException(status_code=503, detail="ORIAN gate not configured")

    # Extract prompt from messages
    prompt = " ".join(m.content for m in request.messages if m.role == "user")
    if not prompt:
        raise HTTPException(status_code=400, detail="No user message found")

    try:
        response_text = _gate.complete(
            prompt=prompt,
            max_tokens=request.max_tokens,
            high_priority=bool(request.priority),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return build_response(
        prompt=prompt,
        response_text=response_text,
        model=request.model,
    )


@app.get("/v1/metrics")
async def metrics() -> dict:
    """Return current cache and system metrics."""
    global _gate
    if _gate is None:
        return {}
    return _gate.metrics()
