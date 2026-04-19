"""
gate.py — FastAPI middleware wrapping LLMGate.

Drop-in middleware for existing FastAPI applications.

Usage:
    from orian_serve.middleware.gate import OriGate
    from orian_serve import LLMGate

    gate = LLMGate(backend=engine)
    app.add_middleware(OriGate, gate=gate)
"""

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
import json


class OriGate(BaseHTTPMiddleware):
    """
    FastAPI middleware that intercepts /v1/chat/completions requests
    and routes them through the LLMGate (cache + rate limiter).

    For requests to other endpoints, the middleware passes through transparently.
    """

    def __init__(self, app, gate: "LLMGate") -> None:
        super().__init__(app)
        self._gate = gate

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path == "/v1/chat/completions" and request.method == "POST":
            try:
                body = await request.json()
                messages = body.get("messages", [])
                prompt = " ".join(m["content"] for m in messages if m.get("role") == "user")
                max_tokens = body.get("max_tokens", 100)
                priority = body.get("priority", 0)

                result = self._gate.complete(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    high_priority=bool(priority),
                )

                response_body = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": result}}],
                    "model": body.get("model", "gpt2"),
                })
                return Response(
                    content=response_body,
                    media_type="application/json",
                )
            except Exception as e:
                error_body = json.dumps({"error": str(e)})
                return Response(content=error_body, status_code=500, media_type="application/json")

        return await call_next(request)
