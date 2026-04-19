"""Library middleware mode for Orian Serve."""
try:
    from orian_serve.middleware.gate import OriGate
    __all__ = ["OriGate"]
except ImportError:
    pass  # fastapi not installed
