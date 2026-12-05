# Ocula — Edge Video Event Intelligence & Grounded Multimodal RAG

**Ocula** is a 100% local, zero-API-key video surveillance intelligence platform combining multi-model real-time threat detection, synchronized trajectory overlays, zero re-inference TURBO heatmaps, Kalman-smoothed incident zoom, semantic LanceDB archive search, and local Vision-Language conversational analysis.

Built to run offline on consumer edge hardware—including Apple Silicon (MPS / MLX), NVIDIA CUDA GPUs, and standard CPUs—without transmitting footage or telemetry to external cloud services.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Pre-Trained Models & Metrics](#pre-trained-models--metrics)
- [Core Capabilities](#core-capabilities)
- [Project Structure](#project-structure)
- [API & WebSocket Endpoints](#api--websocket-endpoints)
- [Quick Start](#quick-start)
- [Benchmark Latency Profile](#benchmark-latency-profile)

---

## Architecture Overview

Ocula separates high-throughput frame perception from on-demand multimodal reasoning:

1. **Ingestion & Browser Normalization (`backend/app/ingestion/`)**
   - Supports uploaded video files (transcoded cleanly to fast-start H.264 MP4 via `imageio-ffmpeg`), image uploads, device camera / WebSocket streams, simulated file feeds, and URL ingestion (`yt-dlp` / `gdown`).
   - Bounded ring buffer queue (`RING_BUFFER_MAX_SIZE = 60`) drops stale frames under load to prevent latency buildup.
2. **Dual-Detector Perception & Multi-Object Tracking (`backend/app/perception/`)**
   - **COCO Object Detector (`yolo11n.pt`)**: Detects people, bags, and vehicles with low-confidence tiny-box filtering to avoid single-frame sliver noise while retaining horizontal fallen subjects.
   - **Custom Threat Object Detector (`threat_yolo.pt`)**: Detects `pistol`, `knife`, `fire`, and `smoke` with per-class confidence thresholds (`0.55` weapons, `0.48` fire/smoke), area caps, aspect-ratio bounds, person-proximity checks, and temporal persistence filtering to prevent false weapon overlays.
   - **Tracking (`SimpleTracker`)**: Class-matched IoU association with centroid-distance fallback for persistent IDs, foot-point trajectories, and dwell times.
   - **6-Class Threat Classifier (`threat_classifier.pt`)**: MobileNetV3-Large classifier fused with YOLO spatial cues and horizontal posture heuristics across `normal`, `violence_fighting`, `weaponized`, `hazard`, `person_down`, and `crowd_incident`.
   - **MIL Anomaly Head (`mil_anomaly_head.pt`)**: Weakly-supervised Multiple-Instance Learning head trained on XD-Violence temporal Swin-RGB features.
3. **Storage & Semantic RAG Layer (`backend/app/storage/`)**
   - **SQLite (`ocula_events.db`)**: Stores events, camera rules, local salted PBKDF2-HMAC user accounts, auth tokens, and persistent user workspace sessions.
   - **Apache Parquet (`storage_data/tracks/*_tracks.parquet`)**: Per-video, timestamp-indexed bounding boxes, class labels, track IDs, and anomaly weights isolated from background stream replays.
   - **LanceDB + MiniLM (`ocula_lancedb`)**: 384-dim `sentence-transformers/all-MiniLM-L6-v2` embeddings indexing analyzed events for cross-video semantic retrieval.
4. **Hybrid Conversational Agent (`backend/app/chatbot/` & `backend/app/vlm_verifier/`)**
   - Routes media requests (`heatmap`, `zoom`, `screenshot`) and exact numeric queries (confirmed person count filtering <3-frame flicker, classification category, incident duration/timestamps) directly to deterministic tools.
   - Routes visual appearance queries (clothing, room layout, posture, objects, open-ended questions) to **`mlx-community/Qwen2.5-VL-3B-Instruct-4bit`** on Apple Silicon MLX using 1–3 sampled un-annotated frames and verified SQLite/Parquet facts.
   - Routes cross-video archive queries to **LanceDB** vector search grounded on retrieved clip summaries.

---

## Pre-Trained Models & Metrics

Pre-trained weights are packaged directly inside the repository so Ocula runs out of the box without downloading datasets or retraining:

| Artifact | Purpose | Architecture / Backbone | Observed Evaluation Metrics |
| :--- | :--- | :--- | :--- |
| `yolo11n.pt` | General COCO object detection | YOLO11n | People, bags, vehicles real-time inference |
| `backend/app/perception/threat_yolo.pt` | Threat object localization (`pistol`, `knife`, `fire`, `smoke`) | Fine-tuned YOLO11 | **0.681 mAP50** overall (`pistol` 0.801, `knife` 0.868, `smoke` 0.573, `fire` 0.481) |
| `backend/app/perception/threat_classifier.pt` | 6-class scene threat classification | MobileNetV3-Large | **90.16% peak val accuracy** (11,989 train / 2,947 video-ID-disjoint val frames; `crowd_incident` 99.25%, `person_down` 97.22%, `weaponized` 97.17%, `hazard` 96.33%, `violence_fighting` 83.50%, `normal` 77.15%) |
| `backend/app/perception/mil_anomaly_head.pt` | Weakly-supervised temporal anomaly scoring | 3-layer MIL MLP (`768 -> 256 -> 32 -> 1`) | **79.68% ROC-AUC**, **49.36% PR-AUC** on 3,950 XD-Violence `swin_rgb` videos |
| Local VLM (auto-downloaded on first run) | Visual & grounded conversational Q&A | `mlx-community/Qwen2.5-VL-3B-Instruct-4bit` | Apple Silicon MLX (~2.1s warm load from cache) |
| Local Embedder (auto-downloaded on first run) | Semantic archive search | `all-MiniLM-L6-v2` | 384-dim normalized LanceDB embeddings |

---

## Core Capabilities

- **Exact Aspect-Ratio Bounding Box Overlay**: Projects normalized `[0..1]` tracked boxes onto HTML5 video frames using `object-fit: contain` geometry synchronized to `video.currentTime`.
- **Zero Re-Inference TURBO Heatmaps (`heatmap.py`)**: Synthesizes Gaussian activity density heatmaps directly from stored Parquet tracks without re-running detection models.
- **Kalman / EMA-Smoothed Incident Zoom (`zoom_inspector.py`)**: Extracts stabilized 16:9 close-up crops around anomalous tracks with optional LAB-space CLAHE low-light enhancement.
- **Multi-Session Workstation (`App.jsx`)**: Upload and inspect multiple clips across isolated sessions via **New Analysis** while preserving and switching between earlier videos, synced overlays, events, and chats in the left sidebar (with one-click session removal).
- **Local Accounts vs. Ephemeral Guest Mode**:
  - **Guest mode (signed out)**: Greets `"Hello, Operator"`; sessions stay in memory only and clear when the page closes.
  - **Signed-in accounts**: Local PBKDF2-HMAC-SHA256 registration/login with dynamic `"Hello, {Name}"` greeting, top-right profile popover menu, and SQLite-backed session/chat restoration across reloads.
- **Dynamic Hardware Inspection**: `GET /api/status` reports host acceleration (`Apple Silicon (MPS)`, NVIDIA CUDA device name, or `Standard CPU`) and active model engine dynamically.

---

## Project Structure

```text
Ocula/
├── start.sh                                  # One-command backend (:8000) + frontend (:5173) launcher
├── requirements.txt                          # Core Python dependencies
├── BENCHMARK_REPORT.md                       # Per-tier latency & cascade efficiency benchmarks
├── yolo11n.pt                                # Base COCO YOLO11n weights
├── backend/
│   ├── run.py                                # Uvicorn ASGI server entrypoint
│   └── app/
│       ├── main.py                           # FastAPI routes, WebSockets, upload pipeline & auth endpoints
│       ├── config.py                         # Storage paths, hardware profiling (CUDA / MPS / CPU) & thresholds
│       ├── ingestion/
│       │   └── stream_manager.py             # Bounded ring-buffer ingestion & simulated stream loop
│       ├── perception/
│       │   ├── detector.py                   # Dual YOLO (COCO + threat_yolo.pt) with geometry/conf guardrails
│       │   ├── threat_engine.py              # Frame/video analyzer fusing MobileNetV3, YOLO & MIL/posture cues
│       │   ├── tracker.py                    # Class-matched IoU + centroid tracker
│       │   ├── threat_classifier.pt          # Trained 6-class MobileNetV3 weights
│       │   ├── threat_classes.json           # Class taxonomy, severities & validation metrics
│       │   ├── threat_yolo.pt                # Trained weapon/fire/smoke YOLO weights
│       │   └── mil_anomaly_head.pt           # Trained XD-Violence MIL anomaly head
│       ├── event_engine/
│       │   ├── rules.py                      # Geometric loitering, tailgating, fall & crowd rules
│       │   ├── temporal_merger.py            # Candidate event debouncing & merging
│       │   └── calibrator.py                 # Confidence calibration & review flagging
│       ├── vlm_verifier/
│       │   └── vlm_runner.py                 # Thread-safe MLX Qwen2.5-VL-3B-Instruct-4bit runner
│       ├── storage/
│       │   ├── db.py                         # SQLite schema (videos, events, users, auth_tokens, user_sessions)
│       │   ├── parquet_logger.py             # Per-video Parquet track logger & isolation helpers
│       │   └── vector_store.py               # LanceDB + all-MiniLM-L6-v2 semantic vector store
│       ├── video_processor/
│       │   ├── heatmap.py                    # Zero re-inference OpenCV TURBO heatmap generator
│       │   └── zoom_inspector.py             # Stabilized 16:9 incident crop & CLAHE clip generator
│       ├── chatbot/
│       │   ├── agent.py                      # Hybrid tool-calling + vision + RAG conversational agent
│       │   └── tools.py                      # Deterministic SQLite, Parquet track & LanceDB retrieval tools
│       └── evaluation/
│           └── benchmark.py                  # Tier latency profiler
└── frontend/
    ├── package.json                          # React + Vite configuration
    └── src/
        ├── App.jsx                           # Multi-session workstation, auth/account & editorial legal views
        ├── App.css                           # Dark liquid-glass workstation + monochrome account styling
        └── components/                       # Canvas & UI subcomponents (StitchDotCanvas, etc.)
```

---

## API & WebSocket Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /api/status` | System status, live FPS/latency metrics, detected `hardware` profile, and active `model_engine` |
| `POST /api/upload` | Ingest video/image, transcode video to H.264 MP4, run threat analysis, persist SQLite/Parquet/LanceDB records |
| `GET /api/tracks/{video_id}` | Fetch per-timestamp normalized bounding boxes and categories for synchronized canvas playback |
| `GET /api/events` | Query stored incident events filterable by `category` and `severity` |
| `POST /api/chat` | Conversational endpoint executing deterministic tools, Qwen2.5-VL visual inspection, or LanceDB RAG search |
| `POST /api/stream/start` | Start simulated file, URL (`yt-dlp`/`gdown`), or webcam stream |
| `POST /api/zones` | Update restricted polygon zones and tripwire coordinates |
| `POST /api/auth/register` | Create local user account (PBKDF2-HMAC-SHA256) and issue bearer token |
| `POST /api/auth/login` | Authenticate user and restore saved `user_sessions` from SQLite |
| `POST /api/auth/logout` | Revoke active bearer token |
| `GET /api/auth/me` | Validate token and return `{ user, sessions }` |
| `PUT /api/user/sessions` | Persist or update a user's workspace session snapshot |
| `DELETE /api/user/sessions/{session_id}` | Delete a saved workspace session from the user's account |
| `WS /ws/live` | Real-time telemetry, bounding boxes, and incoming browser camera frames |

---

## Quick Start

### Prerequisites
- **Python 3.11+** (required for `mlx-lm` / `mlx-vlm` on Apple Silicon; Python 3.9+ works for core PyTorch/YOLO pipeline)
- **Node.js 18+** & `npm`

### 1. Create Environment & Install Dependencies
```bash
# Using uv (recommended) or python3.11 -m venv .venv
uv venv --python 3.11 .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Core API & vision dependencies
pip install -r requirements.txt
pip install pandas pyarrow lancedb sentence-transformers

# Optional: Local Vision-Language Q&A on Apple Silicon Macs (M1/M2/M3/M4)
pip install mlx-lm mlx-vlm
```

### 2. Launch Backend & Frontend

**Option A — Single Command (`start.sh`)**
```bash
./start.sh
```

**Option B — Two Terminals**
```bash
# Terminal 1: FastAPI backend (http://localhost:8000)
.venv/bin/python backend/run.py

# Terminal 2: React + Vite dev server (http://localhost:5173)
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.
> Note: On the first run with VLM/RAG enabled, Hugging Face will cache `sentence-transformers/all-MiniLM-L6-v2` (~91 MB) and `mlx-community/Qwen2.5-VL-3B-Instruct-4bit` (~3.1 GB) locally into `~/.cache/huggingface/hub`.

---

## Benchmark Latency Profile

From [BENCHMARK_REPORT.md](file:///Users/adhyayan_dimri/.gemini/antigravity-ide/scratch/Ocula/BENCHMARK_REPORT.md) (500-frame evaluation on Apple Silicon MPS):

| Tier | Component | Median (`p50`) | `p95` |
| :--- | :--- | :---: | :---: |
| **Tier 0** | Stream Ingestion & Ring Buffer | 0.97 ms | 1.15 ms |
| **Tier 1** | Object Detection & Tracking | 4.55 ms | 4.62 ms |
| **Tier 2** | Geometric Rule Engine & Debounce | 0.30 ms | 0.30 ms |
| **Tier 3** | 4-Bit VLM Verification | 44.90 ms | 45.03 ms |
| **Tier 4** | Fusion, SQLite & LanceDB Vector Store | 1.20 ms | 1.21 ms |
| **Chatbot** | Tool-Calling Grounded RAG Query | 35.01 ms | 35.35 ms |

- **Sustained Stream Throughput:** 28.4 FPS
- **Cascade Efficiency:** 98.0% of frames avoid heavy VLM inference
- **Peak Memory Footprint:** ~3.1 GB
