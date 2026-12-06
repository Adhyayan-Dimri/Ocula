import os
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

from pathlib import Path
import threading
from typing import List, Dict, Any
import cv2
import numpy as np
from ..config import HARDWARE_PROFILE, CLOUD_LITE

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent.parent.parent
THREAT_YOLO_PATH = CURRENT_DIR / "threat_yolo.pt"
COCO_YOLO_PATH = BASE_DIR / "yolo11n.pt"


class ObjectDetector:
    def __init__(self):
        self.device = HARDWARE_PROFILE["device"]
        self.yolo_model = None
        self.threat_model = None
        self._threat_mtime = 0.0
        self._model_initialized = False
        self._lock = threading.Lock()
        if not CLOUD_LITE:
            self._init_model()

    def _init_model(self):
        if self._model_initialized and self.yolo_model is not None:
            return
        self._model_initialized = True
        try:
            from ultralytics import YOLO
            coco_src = str(COCO_YOLO_PATH) if COCO_YOLO_PATH.exists() else "yolo11n.pt"
            self.yolo_model = YOLO(coco_src)
            print(f"[Perception] COCO YOLO11n loaded from {coco_src}.")
        except Exception as e:
            print(f"[Perception Notice] Ultralytics COCO YOLO not initialized ({e}). Using OpenCV fallback.")
            self.yolo_model = None

        if not CLOUD_LITE:
            self._maybe_load_threat_model()

    def _maybe_load_threat_model(self):
        if CLOUD_LITE:
            return
        if not THREAT_YOLO_PATH.exists():
            return
        try:
            mtime = THREAT_YOLO_PATH.stat().st_mtime
            if self.threat_model is not None and mtime <= self._threat_mtime:
                return
            from ultralytics import YOLO
            self.threat_model = YOLO(str(THREAT_YOLO_PATH))
            self._threat_mtime = mtime
            print(f"[Perception] Custom Threat YOLO loaded from {THREAT_YOLO_PATH}.")
        except Exception as e:
            print(f"[Perception Warning] Could not load threat_yolo.pt: {e}")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Returns detections with both pixel and normalized [0..1] coordinates:
        [ {"x1", "y1", "x2", "y2", "nx1", "ny1", "nx2", "ny2", "conf", "class_id", "class_name", "is_threat_obj"} ]
        """
        if frame is None or frame.size == 0:
            return []

        if CLOUD_LITE and not self._model_initialized:
            self._init_model()
        else:
            self._maybe_load_threat_model()
        h, w = frame.shape[:2]
        detections: List[Dict[str, Any]] = []

        def append_box(x1: float, y1: float, x2: float, y2: float, conf: float, cls_id: int, cls_name: str, is_threat_obj: bool):
            cx1 = float(max(0.0, min(x1, w)))
            cy1 = float(max(0.0, min(y1, h)))
            cx2 = float(max(0.0, min(x2, w)))
            cy2 = float(max(0.0, min(y2, h)))
            if cx2 - cx1 < 2.0 or cy2 - cy1 < 2.0:
                return
            detections.append({
                "x1": cx1,
                "y1": cy1,
                "x2": cx2,
                "y2": cy2,
                "nx1": round(cx1 / max(1, w), 5),
                "ny1": round(cy1 / max(1, h), 5),
                "nx2": round(cx2 / max(1, w), 5),
                "ny2": round(cy2 / max(1, h), 5),
                "conf": float(conf),
                "class_id": int(cls_id),
                "class_name": cls_name,
                "is_threat_obj": is_threat_obj,
            })

        # 2. General COCO surveillance objects: person + bags/vehicles
        has_person = False
        frame_area = float(max(1, w * h))
        person_boxes = []
        raw_non_person = []

        # Detect side-by-side stereo Depth|RGB frames (e.g. 640x240 UR Fall / ADL clips where left half is grayscale depth map)
        is_split_depth_rgb = False
        if w >= h * 2 and w >= 320:
            mid_x = w // 2
            left_half = frame[:, :mid_x]
            right_half = frame[:, mid_x:]
            if left_half.ndim == 3 and right_half.ndim == 3:
                left_chroma = float(np.mean(np.abs(left_half[:, :, 0].astype(np.int16) - left_half[:, :, 2].astype(np.int16))))
                right_chroma = float(np.mean(np.abs(right_half[:, :, 0].astype(np.int16) - right_half[:, :, 2].astype(np.int16))))
                if left_chroma < 2.5 and right_chroma >= 6.0:
                    is_split_depth_rgb = True

        def _iou(box_a, box_b):
            xa = max(box_a[0], box_b[0])
            ya = max(box_a[1], box_b[1])
            xb = min(box_a[2], box_b[2])
            yb = min(box_a[3], box_b[3])
            inter = max(0.0, xb - xa) * max(0.0, yb - ya)
            area_a = max(1e-5, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
            area_b = max(1e-5, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
            return inter / (area_a + area_b - inter + 1e-6), inter / min(area_a, area_b)

        if self.yolo_model is not None:
            try:
                imgsz = 640 if (not CLOUD_LITE or min(h, w) <= 280) else 480
                yolo_kwargs = {"verbose": False, "conf": 0.25, "imgsz": imgsz, "rect": True, "classes": [0, 2, 3, 5, 7, 24, 26, 28]}
                with self._lock:
                    results = self.yolo_model(frame, **yolo_kwargs)
                min_other_conf = {
                    2: 0.62,   # car
                    3: 0.68,   # motorcycle (suppress chairs/tripods/fans)
                    5: 0.64,   # bus
                    7: 0.64,   # truck
                    24: 0.65,  # backpack
                    26: 0.68,  # handbag
                    28: 0.72,  # suitcase (suppress crouching/bent people)
                }
                for r in results:
                    for box in r.boxes:
                        coords = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        cls_name = r.names[cls_id]
                        if is_split_depth_rgb and ((float(coords[0]) + float(coords[2])) * 0.5) < (w * 0.5):
                            continue
                        if cls_id != 0:
                            if conf < min_other_conf.get(cls_id, 0.62):
                                continue
                            raw_non_person.append((coords, conf, cls_id, cls_name))
                            continue
                        bw = max(0.0, float(coords[2] - coords[0]))
                        bh = max(0.0, float(coords[3] - coords[1]))
                        area_frac = (bw * bh) / frame_area
                        touches_edge = float(coords[0]) <= 2.0 or float(coords[2]) >= (w - 2.0)
                        if conf < 0.42 and (area_frac < 0.008 or bh < 22.0 or (touches_edge and area_frac < 0.035)):
                            continue
                        has_person = True
                        person_boxes.append((float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])))
                        append_box(coords[0], coords[1], coords[2], coords[3], conf, cls_id, cls_name, False)

                # Drop non-person bag/suitcase/motorcycle boxes overlapping a detected person (crouching/fighting limb false alarms)
                for coords, conf, cls_id, cls_name in raw_non_person:
                    ox1, oy1, ox2, oy2 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
                    ocx, ocy = (ox1 + ox2) * 0.5, (oy1 + oy2) * 0.5
                    overlaps_person = False
                    if cls_id in (3, 24, 26, 28):
                        for px1, py1, px2, py2 in person_boxes:
                            if px1 <= ocx <= px2 and py1 <= ocy <= py2:
                                overlaps_person = True
                                break
                            iou, io_min = _iou((ox1, oy1, ox2, oy2), (px1, py1, px2, py2))
                            if iou >= 0.22 or io_min >= 0.45:
                                overlaps_person = True
                                break
                    if not overlaps_person:
                        append_box(ox1, oy1, ox2, oy2, conf, cls_id, cls_name, False)
            except Exception as e:
                print(f"[Detector Error] {e}")

        # 1. Custom threat objects: pistol, knife, fire, smoke (with strict confidence & geometry guardrails)
        if self.threat_model is not None:
            try:
                with self._lock:
                    t_results = self.threat_model(frame, verbose=False, conf=0.55)
                min_conf_map = {"pistol": 0.78, "knife": 0.78, "fire": 0.62, "smoke": 0.62}
                for r in t_results:
                    for box in r.boxes:
                        coords = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        cls_name = r.names[cls_id]
                        if conf < min_conf_map.get(cls_name, 0.72):
                            continue
                        nw = max(0.0, (float(coords[2]) - float(coords[0])) / max(1, w))
                        nh = max(0.0, (float(coords[3]) - float(coords[1])) / max(1, h))
                        if cls_name in ("pistol", "knife"):
                            # Reject oversized slabs, head-top false positives, and tall skinny strips
                            max_area = 0.16 if has_person else 0.30
                            if (nw * nh) > max_area and conf < 0.90:
                                continue
                            if (nh > 0.48 and nw < 0.24) or (nh / max(nw, 1e-4) > 3.8 and conf < 0.88):
                                continue
                        append_box(coords[0], coords[1], coords[2], coords[3], conf, cls_id, cls_name, True)
            except Exception as e:
                print(f"[Threat Detector Error] {e}")

        if self.yolo_model is not None:
            return detections

        # Lightweight OpenCV contour fallback if ultralytics unavailable
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 1200:
                x, y, bw, bh = cv2.boundingRect(cnt)
                append_box(x, y, x + bw, y + bh, 0.85, 0, "person", False)

        return detections[:15]


detector = ObjectDetector()
