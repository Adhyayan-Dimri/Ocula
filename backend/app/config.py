import os
import platform
from pathlib import Path

CLOUD_LITE = os.environ.get("OCULA_CLOUD_LITE", "").lower() in ("1", "true", "yes")
if CLOUD_LITE:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
STORAGE_DIR = BASE_DIR / "storage_data"
KEYFRAMES_DIR = STORAGE_DIR / "keyframes"
CLIPS_DIR = STORAGE_DIR / "clips"
HEATMAPS_DIR = STORAGE_DIR / "heatmaps"
ZOOMS_DIR = STORAGE_DIR / "zooms"
PARQUET_DIR = STORAGE_DIR / "tracks"
SQLITE_PATH = STORAGE_DIR / "ocula_events.db"
LANCEDB_PATH = STORAGE_DIR / "ocula_lancedb"

for directory in [STORAGE_DIR, KEYFRAMES_DIR, CLIPS_DIR, HEATMAPS_DIR, ZOOMS_DIR, PARQUET_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Hardware Profiling (Detects GPU, Apple Silicon MPS, or CPU)
def detect_hardware_profile():
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            device_name = torch.cuda.get_device_name(0)
            if vram_gb >= 6.0:
                return {"tier": "gpu-high", "device": "cuda", "vram_gb": vram_gb, "name": device_name}
            return {"tier": "gpu-low", "device": "cuda", "vram_gb": vram_gb, "name": device_name}
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {"tier": "apple-silicon", "device": "mps", "vram_gb": 8.0, "name": "Apple Silicon (MPS)"}
    except Exception:
        pass

    # Fallback platform check
    arch = platform.machine()
    system = platform.system()
    if system == "Darwin" and ("arm" in arch or "arm64" in arch):
        return {"tier": "apple-silicon", "device": "mps", "vram_gb": 8.0, "name": "Apple Silicon (M-Series Metal)"}
    return {"tier": "cpu", "device": "cpu", "vram_gb": 0.0, "name": "Standard CPU (OpenVINO / ONNX)"}

HARDWARE_PROFILE = detect_hardware_profile()

# Video Sampling & Detection Pipeline
DEFAULT_DETECTION_FPS = 25.0
VLM_SAMPLE_INTERVAL_SEC = 2.5  # Frames every 2 to 3 seconds for heavy VLM
RING_BUFFER_MAX_SIZE = 60      # Max frames in queue before dropping oldest

# Threat Categories
CATEGORIES = [
    "normal",
    "person_down",
    "fighting",
    "tailgating",
    "crowd_incident",
    "suspicious_activity"
]

SEVERITY_LEVELS = {
    "normal": "low",
    "tailgating": "medium",
    "crowd_incident": "medium",
    "suspicious_activity": "medium",
    "fighting": "high",
    "person_down": "high"
}
