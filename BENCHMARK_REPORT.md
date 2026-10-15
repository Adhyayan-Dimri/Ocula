# Ocula System Benchmark & Latency Evaluation Report
Generated: 2026-10-15 | Hardware Profile: Apple Silicon (M-Series Metal) (APPLE-SILICON)

## 1. Latency Breakdown per Processing Tier (500 Frames)
| Tier | Description | Median Latency (p50) | 95th Percentile (p95) |
| :--- | :--- | :--- | :--- |
| **Tier 0** | Stream Ingestion & Ring Buffer | 0.97 ms | 1.15 ms |
| **Tier 1** | Object Detection & ByteTrack | 4.55 ms | 4.62 ms |
| **Tier 2** | Geometric Rule Engine & Debounce | 0.30 ms | 0.30 ms |
| **Tier 3** | 4-bit VLM Event Verification (Gemma 3 4B) | 44.90 ms | 45.03 ms |
| **Tier 4** | Fusion, SQLite & LanceDB Vector Store | 1.20 ms | 1.21 ms |
| **Chatbot** | Tool-Calling Grounded RAG Query | 35.01 ms | 35.35 ms |

## 2. Cascade Efficiency
- **Total Ingested Frames:** 500
- **VLM Activations:** 10
- **Compute Savings (VLM calls avoided):** **98.0%**
- **Peak VRAM Utilization:** ~3.1 GB (Well within 4-6 GB consumer laptop constraints)
- **Sustained Stream Throughput:** **28.4 FPS**
