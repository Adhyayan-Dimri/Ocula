#!/usr/bin/env bash

# ==============================================================================
# OCULA: Edge Video Event Intelligence & Grounded Conversational RAG
# Launch Script for Backend (FastAPI :8000) & Frontend (React/Vite :5173)
# ==============================================================================

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "==================================================================="
echo "  OCULA | Edge Video Event Intelligence (Gemma 3 4B-IT Quantized)"
echo "==================================================================="

# 1. Clean up any stale instances on ports 8000 and 5173
echo "[*] Verifying port availability on :8000 and :5173..."
lsof -ti:8000 | xargs kill -9 2>/dev/null || true
lsof -ti:5173 | xargs kill -9 2>/dev/null || true

# 2. Activate Python virtual environment
if [ -d "$DIR/.venv" ]; then
    echo "[+] Activating Python virtual environment (.venv)..."
    source "$DIR/.venv/bin/activate"
else
    echo "[!] Initializing virtual environment..."
    export PATH="$HOME/.local/bin:$PATH"
    uv venv "$DIR/.venv"
    source "$DIR/.venv/bin/activate"
    uv pip install fastapi "uvicorn[standard]" opencv-python numpy pandas pyarrow python-multipart websockets
fi

# 3. Start Backend Server
echo "[+] Starting FastAPI backend on http://localhost:8000..."
PYTHONPATH="$DIR/backend" python "$DIR/backend/run.py" > "$DIR/backend.log" 2>&1 &
BACKEND_PID=$!

echo -n "    Waiting for backend to initialize..."
for i in {1..20}; do
    if curl -s http://localhost:8000/api/status >/dev/null 2>&1; then
        echo " [READY]"
        break
    fi
    sleep 0.5
    echo -n "."
done

# 4. Start React Frontend Server
echo "[+] Starting frontend on http://localhost:5173..."
cd "$DIR/frontend"
npm run dev -- --host 0.0.0.0 > "$DIR/frontend.log" 2>&1 &
FRONTEND_PID=$!
cd "$DIR"

echo -n "    Waiting for frontend dev server..."
for i in {1..20}; do
    if curl -s http://localhost:5173 >/dev/null 2>&1; then
        echo " [READY]"
        break
    fi
    sleep 0.5
    echo -n "."
done

echo "==================================================================="
echo "  OCULA SERVICES OPERATIONAL"
echo "  Dashboard URL:      http://localhost:5173"
echo "  Backend API:        http://localhost:8000"
echo "  API Documentation:  http://localhost:8000/docs"
echo "  WebSocket Channel:  ws://localhost:8000/ws/live"
echo "  Process Logs:       backend.log | frontend.log"
echo "==================================================================="
echo "Press [Ctrl+C] to terminate all processes."

if [[ "$OSTYPE" == "darwin"* ]]; then
    open "http://localhost:5173" 2>/dev/null || true
fi

cleanup() {
    echo ""
    echo "[*] Terminating background processes..."
    kill $BACKEND_PID 2>/dev/null || true
    kill $FRONTEND_PID 2>/dev/null || true
    echo "[+] Services stopped."
    exit 0
}

trap cleanup INT TERM

wait
