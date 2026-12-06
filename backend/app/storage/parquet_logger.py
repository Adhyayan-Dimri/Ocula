import json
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
                "fw": int(t.get("fw", 0)) if t.get("fw") else None,
                "fh": int(t.get("fh", 0)) if t.get("fh") else None,
                "class_name": t.get("class_name", "person"),
                "confidence": float(t.get("confidence", 0.9)),
                "anomaly_weight": float(t.get("anomaly_weight", 0.0)),
                "category": t.get("category", "normal")
            })

    def clear_video(self, video_id: str):
        self.buffer = [r for r in self.buffer if r.get("video_id") != video_id]
        for suffix in ("_tracks.parquet", "_tracks.json"):
            p = PARQUET_DIR / f"{video_id}{suffix}"
            if p.exists():
                p.unlink()

    def flush(self, video_id: str):
        rows = [r for r in self.buffer if r.get("video_id") == video_id]
        self.buffer = [r for r in self.buffer if r.get("video_id") != video_id]
        if not rows:
            return None
        if CLOUD_LITE:
            json_path = PARQUET_DIR / f"{video_id}_tracks.json"
            with open(json_path, "w") as f:
                json.dump(rows, f)
            return str(json_path)
        import pandas as pd
        df = pd.DataFrame(rows)
        parquet_path = PARQUET_DIR / f"{video_id}_tracks.parquet"
        df.to_parquet(str(parquet_path), index=False)
        return str(parquet_path)

    def get_tracks_rows(self, video_id: str) -> List[Dict[str, Any]]:
        json_path = PARQUET_DIR / f"{video_id}_tracks.json"
        if json_path.exists():
            try:
                with open(json_path, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        if not CLOUD_LITE:
            parquet_path = PARQUET_DIR / f"{video_id}_tracks.parquet"
            if parquet_path.exists():
                import pandas as pd
                return pd.read_parquet(str(parquet_path)).to_dict("records")
        return [r for r in self.buffer if r.get("video_id") == video_id]

    def get_tracks_dataframe(self, video_id: str):
        import pandas as pd
        parquet_path = PARQUET_DIR / f"{video_id}_tracks.parquet"
        if parquet_path.exists():
            return pd.read_parquet(str(parquet_path))
        json_path = PARQUET_DIR / f"{video_id}_tracks.json"
        if json_path.exists():
            try:
                with open(json_path, "r") as f:
                    rows = json.load(f)
                if rows:
                    return pd.DataFrame(rows)
            except Exception:
                pass
        if self.buffer:
            df = pd.DataFrame(self.buffer)
            return df[df["video_id"] == video_id]
        return pd.DataFrame()

track_logger = TrackLogger()
