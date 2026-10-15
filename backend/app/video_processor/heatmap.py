import os
import cv2
import numpy as np
import pandas as pd
import subprocess
from pathlib import Path
from typing import Optional
from ..config import HEATMAPS_DIR
from ..storage.parquet_logger import track_logger

def generate_heatmap_video(
    source_video_path: str,
    video_id: str,
    output_filename: Optional[str] = None,
    category_filter: Optional[str] = None,
    decay_rate: float = 0.98,
    sigma: float = 28.0,
    alpha: float = 0.42
) -> str:
    """
    Reads existing track logs from Parquet and blends an activity heatmap
    onto the source video without re-running object detection.
    """
    if not output_filename:
        output_filename = f"{video_id}_heatmap.mp4"
    output_path = HEATMAPS_DIR / output_filename

    # Load tracks from Parquet
    df = track_logger.get_tracks_dataframe(video_id)
    if not df.empty and category_filter and category_filter != "all":
        df = df[df["category"] == category_filter]

    cap = cv2.VideoCapture(source_video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    temp_raw = str(HEATMAPS_DIR / f"temp_{output_filename}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_raw, fourcc, fps, (width, height))

    heat_grid = np.zeros((height, width), dtype=np.float32)
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps
        heat_grid *= decay_rate

        if not df.empty:
            # Query tracks near this timestamp
            current_tracks = df[(df["timestamp"] >= timestamp - 0.5 / fps) & 
                                (df["timestamp"] <= timestamp + 0.5 / fps)]

            for _, row in current_tracks.iterrows():
                cx = int((row["x1"] + row["x2"]) / 2)
                cy = int(row["y2"])  # foot point
                weight = float(row.get("anomaly_weight", 1.0))
                if weight <= 0.0:
                    weight = 1.0

                radius = int(3 * sigma)
                x_min, x_max = max(0, cx - radius), min(width, cx + radius)
                y_min, y_max = max(0, cy - radius), min(height, cy + radius)

                if x_max > x_min and y_max > y_min:
                    y_coords, x_coords = np.ogrid[y_min:y_max, x_min:x_max]
                    dist_sq = (x_coords - cx)**2 + (y_coords - cy)**2
                    blob = weight * np.exp(-dist_sq / (2.0 * sigma**2))
                    heat_grid[y_min:y_max, x_min:x_max] += blob

        # Normalize and apply TURBO colormap
        max_val = np.max(heat_grid)
        if max_val > 0.01:
            norm_heat = np.clip(heat_grid / max_val, 0, 1)
        else:
            norm_heat = heat_grid

        heat_uint8 = (norm_heat * 255).astype(np.uint8)
        colored_heat = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_TURBO)

        mask = norm_heat > 0.08
        blended = frame.copy()
        blended[mask] = cv2.addWeighted(frame, 1.0 - alpha, colored_heat, alpha, 0)[mask]

        out.write(blended)
        frame_idx += 1

    cap.release()
    out.release()

    # Finalize with ffmpeg if available, otherwise keep raw mp4
    try:
        cmd = [
            "ffmpeg", "-y", "-i", temp_raw, "-i", source_video_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-map", "0:v:0", "-map", "1:a:0?",
            str(output_path)
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if os.path.exists(temp_raw):
            os.remove(temp_raw)
    except Exception:
        # Fallback rename
        if os.path.exists(temp_raw):
            os.replace(temp_raw, str(output_path))

    return str(output_path)
