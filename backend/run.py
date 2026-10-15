import sys
from pathlib import Path
import uvicorn

# Ensure backend directory is in sys.path
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import HARDWARE_PROFILE

if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"🚀 Launching Ocula Live Video Event Intelligence System")
    print(f"   Detected Hardware Profile: {HARDWARE_PROFILE['name']} ({HARDWARE_PROFILE['tier'].upper()})")
    print(f"   API Server: http://localhost:8000")
    print(f"   WebSocket:  ws://localhost:8000/ws/live")
    print(f"{'='*60}\n")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
