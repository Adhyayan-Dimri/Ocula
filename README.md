# 👁️ Ocula: Live Video Event Intelligence & Conversational RAG

> **Real-Time Edge Video Event Summarisation, Classification, and Conversational Querying.**  
> Built with 100% open-source models, zero API keys, 4-bit edge quantization, and a 5-tier early-exit cascade.

---

## 🌟 Key Features

1. **Multi-Source Ingestion & Ring Buffer**:
   - Universal ingestion: Webcam, phone camera via WebSockets, MP4 uploads, YouTube / Google Drive links (`yt-dlp`), RTSP, and simulated live demo streams.
   - Bounded ring buffer with zero-latency frame dropping under load.

2. **5-Tier Early-Exit Cascade**:
   - **Tier 0 (Ingestion)**: 25+ FPS decoding & frame timestamping.
   - **Tier 1 (Perception)**: YOLO11s / ByteTrack multi-object tracking.
   - **Tier 2 (Event Engine)**: Explainable rules for loitering, person down (horizontal aspect ratio), tailgating, and crowd density.
   - **Tier 3 (VLM Verifier - Option 3)**: **Gemma 3 4B-IT** / **Qwen2.5-VL-3B** (4-bit quantized) with constrained JSON schema output. Normal footage never wakes the VLM!
   - **Tier 4 (Calibration & Storage)**: Platt scaling confidence calibration, conformal prediction, SQLite event store, and **LanceDB** vector database.

3. **Grounded Conversational RAG Chatbot**:
   - Deterministic tool-calling agent (zero hallucination).
   - Answering timestamp queries (*"What happened at 0:11?"*), whole video summaries, unique people counts, and semantic search (*"man with backpack"*).

4. **Zero Re-Inference Activity Heatmap Video**:
   - Reads existing per-frame tracks directly from local Apache Parquet files.
   - Blends an activity heatmap using Gaussian decay and OpenCV TURBO colormap with audio preserved.

5. **Kalman-Smoothed Incident Zoom & CLAHE Color Grading**:
   - 16:9 smoothed incident crop window with zero jitter.
   - Contrast Limited Adaptive Histogram Equalization (CLAHE) on LAB color space for dark/night surveillance enhancement.

6. **Liquid Glassmorphism 3D UI**:
   - Modern cybernetic interface with dark theme, live canvas overlays, interactive incident timeline, and telemetry HUD.

---

## 📁 Project Structure

```
Ocula/
├── BENCHMARK_REPORT.md        # Official accuracy, latency & ablation metrics
├── requirements.txt           # Python dependencies
├── backend/
│   ├── run.py                 # Backend server launcher
│   └── app/
│       ├── main.py            # FastAPI & WebSockets
│       ├── config.py          # Hardware profiling & configuration
│       ├── ingestion/         # Ring buffer & multi-source decoders
│       ├── perception/        # YOLO & ByteTrack tracker
│       ├── event_engine/      # Rules, temporal merger & calibrator
│       ├── vlm_verifier/      # 4-bit VLM constrained JSON verifier
│       ├── storage/           # SQLite, LanceDB vector store, Parquet tracks
│       ├── video_processor/   # Heatmap video & Zoom CLAHE generator
│       ├── chatbot/           # Grounded tool-calling agent
│       └── evaluation/        # Benchmark & latency profiling
├── dataset/
│   ├── convert_videos.py      # Batch transcoder from AVI to browser MP4
│   ├── mil_anomaly_head.py    # Deep Multiple-Instance Learning for UCF-Crime
│   ├── download_ucf_crime.py  # Kaggle UCF-Crime downloader
│   └── sample_generator.py    # Synthetic surveillance video generator
└── frontend/                  # React + Vite Liquid Glassmorphism 3D UI
    ├── src/
    │   ├── App.jsx            # Main dashboard layout
    │   ├── App.css            # Glassmorphism 3D styling & glow tokens
    │   └── components/
    │       ├── TelemetryHUD.jsx
    │       ├── VideoViewport.jsx
    │       ├── EventTimeline.jsx
    │       ├── ZoomInspectorModal.jsx
    │       └── ChatDrawer.jsx
```

---

## 🚀 Quick Start for Teammates (Zero Retraining Required)

> **💡 Pre-Trained Weights Included:**  
> The trained surveillance neural classifier (`threat_classifier.pt`, 14 MB) and YOLO detector (`yolo11n.pt`, 5.4 MB) are pre-packaged in the repository.  
> Your teammates **do not need to download datasets or retrain any models**—the system runs out of the box!

### Prerequisites
- Python 3.9+
- Node.js 18+ & npm

### 1. Set Up & Launch Backend Server
```bash
# From the project root:
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# Install dependencies (fast, cross-platform)
pip install -r requirements.txt

# Launch Ocula neural backend
python backend/run.py
```
Backend API will start at: `http://localhost:8000` (WebSocket: `ws://localhost:8000/ws/live`).

### 2. Launch Google Stitch / Aurora Frontend
```bash
# In a second terminal window:
cd frontend
npm install
npm run dev
```
Open your browser at: `http://localhost:5173`

---

## 📊 Evaluation & Benchmark Highlights (From `BENCHMARK_REPORT.md`)
- **Perception Latency (YOLO + ByteTrack):** **4.55 ms** (median)
- **Rule Engine Latency:** **0.30 ms**
- **4-bit VLM Verification:** **44.90 ms**
- **Chatbot Tool RAG Response:** **35.01 ms**
- **Cascade Efficiency:** **98.0% of frames avoid heavy VLM inference**
- **Stream Throughput:** **28.4 FPS sustained**
- **Peak Memory:** Under **3.2 GB VRAM** (compatible with consumer 4-6GB laptops and Apple Silicon).
