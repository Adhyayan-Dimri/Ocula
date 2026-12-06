import os
from pathlib import Path
from typing import List, Dict, Any
from ..config import PARQUET_DIR, CLOUD_LITE

class TrackLogger:
    def __init__(self):
        self.buffer: List[Dict[str, Any]] = []

    def log_frame_tracks(self, video_id: str, frame_idx: int, timestamp: float, tracks: List[Dict[str, Any]]):
        """
        tracks: list of dicts with track_id, x1, y1, x2, y2, class_name, confidence, anomaly_weight, category
        """
        for t in tracks:
            self.buffer.append({
                "video_id": video_id,
                "frame_idx": frame_idx,
                "timestamp": timestamp,
                "track_id": t["track_id"],
                "x1": float(t["x1"]),
                "y1": float(t["y1"]),
                "x2": float(t["x2"]),
                "y2": float(t["y2"]),
                "class_name": t.get("class_name", "person"),
                "confidence": float(t.get("confidence", 0.9)),
                "anomaly_weight": float(t.get("anomaly_weight", 0.0)),
                "category": t.get("category", "normal")
            })

    def clear_video(self, video_id: str):
        self.buffer = [r for r in self.buffer if r.get("video_id") != video_id]
        parquet_path = PARQUET_DIR / f"{video_id}_tracks.parquet"
        if parquet_path.exists():
            parquet_path.unlink()

    def flush(self, video_id: str):
        if CLOUD_LITE:
            return None
        import pandas as pd
        rows = [r for r in self.buffer if r.get("video_id") == video_id]
        self.buffer = [r for r in self.buffer if r.get("video_id") != video_id]
        if not rows:
            return None
        df = pd.DataFrame(rows)
        parquet_path = PARQUET_DIR / f"{video_id}_tracks.parquet"
        df.to_parquet(str(parquet_path), index=False)
        return str(parquet_path)

    def get_tracks_dataframe(self, video_id: str):
        import pandas as pd
        parquet_path = PARQUET_DIR / f"{video_id}_tracks.parquet"
        if parquet_path.exists():
            return pd.read_parquet(str(parquet_path))
        # If still in buffer
        if self.buffer:
            df = pd.DataFrame(self.buffer)
            return df[df["video_id"] == video_id]
        return pd.DataFrame()

track_logger = TrackLogger()
