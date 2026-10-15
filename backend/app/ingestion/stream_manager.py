import os
import cv2
import time
import queue
import threading
import subprocess
from typing import Optional, Generator, Tuple
import numpy as np
from ..config import RING_BUFFER_MAX_SIZE, DEFAULT_DETECTION_FPS

class StreamIngestionManager:
    """
    Ingests live webcam, phone browser streams, simulated streams, YouTube & GDrive links.
    Maintains a thread-safe bounded ring buffer that drops oldest frames under load.
    """
    def __init__(self):
        self.frame_queue = queue.Queue(maxsize=RING_BUFFER_MAX_SIZE)
        self.dropped_frames_counter = 0
        self.is_running = False
        self.source_type = "idle"
        self.worker_thread: Optional[threading.Thread] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.current_timestamp: float = 0.0

    def push_frame(self, frame: np.ndarray, timestamp: Optional[float] = None):
        """Used by WebSocket receiver when phone/webcam pushes frames."""
        if timestamp is None:
            timestamp = time.time()
        
        self.current_timestamp = timestamp
        self.latest_frame = frame

        if self.frame_queue.full():
            try:
                # Drop oldest frame to ensure zero latency buildup
                self.frame_queue.get_nowait()
                self.dropped_frames_counter += 1
            except queue.Empty:
                pass

        self.frame_queue.put((timestamp, frame))

    def start_simulated_stream(self, video_path: str, target_fps: float = DEFAULT_DETECTION_FPS):
        """Replays an offline file at real-time speed for realistic live demonstrations."""
        self.stop()
        self.is_running = True
        self.source_type = "simulated_file"

        def _worker():
            cap = cv2.VideoCapture(video_path)
            frame_delay = 1.0 / target_fps
            t_start = time.time()
            frame_idx = 0

            while self.is_running and cap.isOpened():
                loop_start = time.time()
                ret, frame = cap.read()
                if not ret:
                    # Loop video for continuous monitoring demo
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    continue

                simulated_time = frame_idx / target_fps
                self.push_frame(frame, simulated_time)
                frame_idx += 1

                elapsed = time.time() - loop_start
                sleep_time = max(0.001, frame_delay - elapsed)
                time.sleep(sleep_time)

            cap.release()

        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()

    def download_youtube_or_drive(self, url: str, output_path: str) -> bool:
        """Downloads YouTube or public Google Drive videos using yt-dlp or gdown."""
        try:
            if "youtube.com" in url or "youtu.be" in url:
                cmd = ["yt-dlp", "-f", "mp4[height<=720]/best[height<=720]", "-o", output_path, url]
                subprocess.run(cmd, check=True)
                return True
            elif "drive.google.com" in url:
                import gdown
                gdown.download(url, output_path, quiet=False)
                return True
        except Exception as e:
            print(f"[Ingestion Download Error] {e}")
        return False

    def stop(self):
        self.is_running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)
        # Flush queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

stream_manager = StreamIngestionManager()
