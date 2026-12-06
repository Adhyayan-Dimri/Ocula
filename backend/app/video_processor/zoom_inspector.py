import os
import cv2
import numpy as np
import subprocess
from typing import List, Optional
from ..config import ZOOMS_DIR

def apply_clahe_color_grading(bgr_image: np.ndarray, clip_limit: float = 2.5, tile_grid_size=(8, 8)) -> np.ndarray:
    """
    Applies CLAHE on the Lightness channel of LAB color space.
    Enhances contrast in low-light and nighttime CCTV without washing out colors.
    """
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l)
    enhanced_lab = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

class SmoothedZoomWindow:
    def __init__(self, alpha: float = 0.15, padding: float = 0.25):
        self.alpha = alpha
        self.padding = padding
        self.current_box: Optional[np.ndarray] = None

    def update(self, detected_box: List[float], frame_shape: tuple) -> List[int]:
        h_frame, w_frame = frame_shape[:2]
        x1, y1, x2, y2 = detected_box

        # Add protective padding
        bw, bh = x2 - x1, y2 - y1
        x1 = max(0, x1 - bw * self.padding)
        y1 = max(0, y1 - bh * self.padding)
        x2 = min(w_frame, x2 + bw * self.padding)
        y2 = min(h_frame, y2 + bh * self.padding)

        # Enforce 16:9 aspect ratio
        box_w = x2 - x1
        target_h = box_w * (9.0 / 16.0)
        center_y = (y1 + y2) / 2.0
        y1 = max(0, center_y - target_h / 2.0)
        y2 = min(h_frame, center_y + target_h / 2.0)

        target_box = np.array([x1, y1, x2, y2], dtype=np.float32)

        if self.current_box is None:
            self.current_box = target_box
        else:
            self.current_box = self.alpha * target_box + (1.0 - self.alpha) * self.current_box

        return [int(v) for v in self.current_box]

def generate_zoom_incident_clip(
    source_video_path: str,
    start_sec: float,
    end_sec: float,
    bbox: List[float],
    output_filename: str,
    enable_clahe: bool = True
) -> str:
    """
    Generates a jitter-free, smoothed zoom-in video clip of an incident
    with optional CLAHE low-light enhancement.
    """
    output_path = ZOOMS_DIR / output_filename
    temp_raw = str(ZOOMS_DIR / f"temp_{output_filename}")

    cap = cv2.VideoCapture(source_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, (start_sec - 1.0)) * 1000)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_raw, fourcc, fps, (1280, 720))
    smoother = SmoothedZoomWindow(alpha=0.15, padding=0.30)

    duration_sec = (end_sec - start_sec) + 2.0
    total_frames = int(duration_sec * fps)
    frame_count = 0

    while cap.isOpened() and frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        crop_box = smoother.update(bbox, frame.shape)
        x1, y1, x2, y2 = crop_box
        
        # Guard against zero-area crops
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            x1, y1, x2, y2 = 0, 0, frame.shape[1], frame.shape[0]

        cropped = frame[y1:y2, x1:x2]

        if enable_clahe:
            cropped = apply_clahe_color_grading(cropped)

        display_frame = cv2.resize(cropped, (1280, 720), interpolation=cv2.INTER_LANCZOS4)
        
        # Burn-in zoom HUD overlay badge
        cv2.putText(display_frame, f"ZOOM INSPECTOR [ENHANCED] - SEC {start_sec:.1f} to {end_sec:.1f}", 
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 242, 254), 2, cv2.LINE_AA)

        out.write(display_frame)
        frame_count += 1

    cap.release()
    out.release()

    # Transcode with imageio_ffmpeg if available
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y", "-i", temp_raw,
            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_path)
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if os.path.exists(temp_raw):
            os.remove(temp_raw)
    except Exception:
        if os.path.exists(temp_raw):
            os.replace(temp_raw, str(output_path))

    return str(output_path)
