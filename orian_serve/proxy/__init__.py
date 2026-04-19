"""Proxy package — OpenAI-compatible standalone proxy server."""
from orian_serve.proxy.router import Router

__all__ = ["Router"]

try:
    from orian_serve.proxy.server import app, configure
    __all__ += ["app", "configure"]
except ImportError:
    pass  # fastapi not installed — proxy server mode unavailable
