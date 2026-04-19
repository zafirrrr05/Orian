#!/bin/bash
# ORIAN Serve container entrypoint

set -e

BACKEND=${BACKEND:-"https://api.openai.com"}
MODEL=${MODEL:-"gpt2"}
PORT=${PORT:-8080}
QUANTIZE=${QUANTIZE:-"false"}
CACHE_THRESHOLD=${CACHE_THRESHOLD:-"0.92"}

echo "╔══════════════════════════════════════════╗"
echo "║           ORIAN Serve v0.1.0             ║"
echo "╚══════════════════════════════════════════╝"
echo "  Backend:         $BACKEND"
echo "  Model:           $MODEL"
echo "  Port:            $PORT"
echo "  Quantize:        $QUANTIZE"
echo "  Cache threshold: $CACHE_THRESHOLD"
echo ""

# Start the proxy server
exec python -c "
import uvicorn
from orian_serve.proxy.server import app, configure
from orian_serve import LLMGate

backend = '$BACKEND'
if backend == 'local':
    from orian_infer import Engine
    backend = Engine(model='$MODEL', quantize=$([[ '$QUANTIZE' == 'true' ]] && echo 'True' || echo 'False'))

gate = LLMGate(
    backend=backend,
    cache_threshold=$CACHE_THRESHOLD,
    model_name='$MODEL',
)
configure(gate)
uvicorn.run(app, host='0.0.0.0', port=$PORT, log_level='info')
"
