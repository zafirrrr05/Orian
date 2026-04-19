"""
router.py — Request router: directs incoming requests to the configured backend.

Backend can be:
  - An Orian Infer Engine instance (local CPU inference)
  - An HTTP URL (proxied upstream API like OpenAI)
"""

try:
    import httpx
    _HTTPX_AVAILABLE = True
except ImportError:
    _HTTPX_AVAILABLE = False


class Router:
    """
    Routes inference requests to the appropriate backend.

    Usage:
        router = Router(backend=engine)
        response = router.complete("Hello world", max_tokens=50)

        router = Router(backend="https://api.openai.com")
        response = router.complete("Hello world", max_tokens=50)
    """

    def __init__(self, backend: "Engine | str", model: str = "gpt2") -> None:
        """
        Args:
            backend: Either an Engine instance or an HTTP base URL string
            model:   Model name (used when proxying to HTTP backend)
        """
        self.model = model
        if isinstance(backend, str):
            self._mode = "http"
            self._url = backend.rstrip("/")
            if _HTTPX_AVAILABLE:
                self._client = httpx.Client(timeout=120.0)
            else:
                self._client = None
        else:
            self._mode = "engine"
            self._engine = backend

    def complete(self, prompt: str, max_tokens: int = 100) -> str:
        """
        Generate a completion for a prompt.

        Args:
            prompt:     Input text
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text string
        """
        if self._mode == "engine":
            return self._engine.generate(prompt, max_tokens=max_tokens)
        else:
            return self._http_complete(prompt, max_tokens)

    def _http_complete(self, prompt: str, max_tokens: int) -> str:
        """Proxy the request to an upstream HTTP API."""
        if not _HTTPX_AVAILABLE or self._client is None:
            raise RuntimeError(
                "httpx is required for HTTP backend mode. "
                "Install with: pip install httpx"
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        try:
            resp = self._client.post(
                f"{self._url}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"Upstream API error: {e}") from e

    def close(self) -> None:
        if self._mode == "http" and hasattr(self, "_client"):
            self._client.close()
