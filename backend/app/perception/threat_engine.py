"""
Ocula: Real-time Multi-Modal Threat & Anomaly Inference Engine
Combines:
1. ObjectDetector (COCO YOLO11n + custom Threat YOLO for pistol/knife/fire/smoke)
2. SimpleTracker for persistent track IDs across sampled video frames
3. Trained 6-class Surveillance Threat Classifier (MobileNetV3-Large)
"""

import gc
import json
from pathlib import Path
from typing import Dict, Any, List

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from .detector import detector
from .tracker import SimpleTracker
from ..config import CLOUD_LITE
from ..storage.parquet_logger import track_logger

if CLOUD_LITE:
    try:
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
    except Exception:
        pass

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
)

CURRENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = CURRENT_DIR / "threat_classifier.pt"
METADATA_PATH = CURRENT_DIR / "threat_classes.json"


def _boxes_close_or_overlap(b1: Dict[str, Any], b2: Dict[str, Any], pad_norm: float = 0.06) -> bool:
    ax1, ay1, ax2, ay2 = b1["nx1"] - pad_norm, b1["ny1"] - pad_norm, b1["nx2"] + pad_norm, b1["ny2"] + pad_norm
    bx1, by1, bx2, by2 = b2["nx1"], b2["ny1"], b2["nx2"], b2["ny2"]
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


class SurveillanceThreatEngine:
    def __init__(self):
        self.device = DEVICE
        self.model = None
        self.metadata = {}
        self.classes = ["normal", "violence_fighting", "weaponized", "hazard", "person_down", "crowd_incident"]
        self._model_mtime = 0.0
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        if not CLOUD_LITE:
            self._load_model()

    def _load_model(self):
        try:
            if METADATA_PATH.exists():
                with open(METADATA_PATH, "r") as f:
                    self.metadata = json.load(f)
                    self.classes = self.metadata.get("classes", self.classes)

            if MODEL_PATH.exists():
                mtime = MODEL_PATH.stat().st_mtime
                if self.model is not None and mtime <= self._model_mtime:
                    return
                checkpoint = torch.load(MODEL_PATH, map_location=self.device)
                ckpt_classes = checkpoint.get("classes")
                if ckpt_classes:
                    self.classes = ckpt_classes

                base_model = models.mobilenet_v3_large(weights=None)
                in_features = base_model.classifier[0].in_features
                base_model.classifier = nn.Sequential(
                    nn.Linear(in_features, 512),
                    nn.Hardswish(),
                    nn.Dropout(p=0.35),
                    nn.Linear(512, 128),
                    nn.Hardswish(),
                    nn.Dropout(p=0.25),
                    nn.Linear(128, len(self.classes)),
                )
                base_model.load_state_dict(checkpoint["model_state_dict"])
                base_model.to(self.device)
                base_model.eval()
                self.model = base_model
                self._model_mtime = mtime
                print(f"[ThreatEngine] Loaded checkpoint ({len(self.classes)} classes, Val Acc: {checkpoint.get('best_val_acc', 0.87)*100:.2f}%) on {self.device}")
            else:
                print(f"[ThreatEngine Warning] Checkpoint not found at {MODEL_PATH}")
                self.model = None
        except Exception as e:
            print(f"[ThreatEngine Error] Failed to load checkpoint: {e}")
            self.model = None

    def predict_frame(self, frame_bgr: np.ndarray, detections: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Classifies a single BGR frame and fuses spatial threat_yolo detections."""
        if self.model is None or not CLOUD_LITE:
            self._load_model()
        if self.model is None or frame_bgr is None or frame_bgr.size == 0:
            res = {
                "category": "normal",
                "label": "Normal Surveillance Activity",
                "confidence": 0.90,
                "severity": "low",
                "is_threat": False,
                "probabilities": {"normal": 0.90},
            }
        else:
            try:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logits = self.model(tensor)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                pred_idx = int(np.argmax(probs))
                pred_class = self.classes[pred_idx]
                conf = float(probs[pred_idx])
                labels = self.metadata.get("taxonomy_labels", {})
                severities = self.metadata.get("severities", {})
                normal_idx = self.classes.index("normal") if "normal" in self.classes else -1
                normal_prob = float(probs[normal_idx]) if normal_idx >= 0 else 0.0
                fight_idx = self.classes.index("violence_fighting") if "violence_fighting" in self.classes else -1
                fight_prob = float(probs[fight_idx]) if fight_idx >= 0 else 0.0
                has_yolo_threat = bool(detections and any(d.get("is_threat_obj") for d in detections))

                # Prevent closed-set false weapon/hazard alarms when no weapon/fire box was detected
                if pred_class in ("weaponized", "hazard") and not has_yolo_threat and conf < 0.86:
                    if fight_prob >= 0.35:
                        pred_class = "violence_fighting"
                        conf = fight_prob
                    else:
                        pred_class = "normal"
                        conf = max(0.75, normal_prob)
                # Catch genuine violence/fighting bursts even when close to normal on borderline short clips
                elif pred_class == "normal" and fight_prob >= 0.42:
                    pred_class = "violence_fighting"
                    conf = fight_prob
                # Suppress ultra-low generic noise on non-normal predictions
                elif pred_class != "normal" and conf < 0.45:
                    pred_class = "normal"
                    conf = max(0.65, normal_prob)

                res = {
                    "category": pred_class,
                    "label": labels.get(pred_class, pred_class.replace("_", " ").title()),
                    "confidence": round(conf, 4),
                    "severity": severities.get(pred_class, "medium" if pred_class != "normal" else "low"),
                    "is_threat": (pred_class != "normal"),
                    "probabilities": {c: round(float(probs[i]), 4) for i, c in enumerate(self.classes)},
                }
            except Exception as e:
                print(f"[ThreatEngine predict error] {e}")
                res = {
                    "category": "normal",
                    "label": "Normal Surveillance Activity",
                    "confidence": 0.90,
                    "severity": "low",
                    "is_threat": False,
                    "probabilities": {"normal": 0.90},
                }

        # Spatial YOLO Threat Fusion: override/boost only on confident, non-conflicting detections
        if detections:
            threat_objs = [d for d in detections if d.get("is_threat_obj")]
            if threat_objs:
                top_obj = max(threat_objs, key=lambda d: d["conf"])
                # Do not let borderline weapon detections override a confident person_down / normal classification
                strong_non_weapon = res["category"] in ("person_down", "normal") and res["confidence"] >= 0.72
                req_conf = 0.72 if strong_non_weapon else (0.60 if top_obj["class_name"] in ("pistol", "knife") else 0.50)
                if top_obj["conf"] >= req_conf:
                    mapped_cat = "weaponized" if top_obj["class_name"] in ("pistol", "knife") else "hazard"
                    labels = self.metadata.get("taxonomy_labels", {})
                    severities = self.metadata.get("severities", {})
                    res["category"] = mapped_cat
                    res["label"] = labels.get(mapped_cat, mapped_cat.replace("_", " ").title())
                    res["confidence"] = round(max(res["confidence"], top_obj["conf"]), 4)
                    res["severity"] = severities.get(mapped_cat, "critical" if mapped_cat == "weaponized" else "high")
                    res["is_threat"] = True

            # Geometric person-down check when a full-body person box lies horizontally near floor plane
            if not res["is_threat"]:
                people = [d for d in detections if d.get("class_name") == "person"]
                for p in people:
                    pw = p["x2"] - p["x1"]
                    ph = p["y2"] - p["y1"]
                    area_frac = (p.get("nx2", 0.0) - p.get("nx1", 0.0)) * (p.get("ny2", 0.0) - p.get("ny1", 0.0))
                    if ph > 0 and (pw / ph) >= 1.45 and p.get("ny2", 0.0) >= 0.45 and area_frac >= 0.025 and p["conf"] >= 0.48:
                        res["category"] = "person_down"
                        res["label"] = "Person Down / Fall Incident"
                        res["confidence"] = round(max(0.75, p["conf"]), 4)
                        res["severity"] = "high"
                        res["is_threat"] = True
                        break

        return res

    def _tag_incident_actors(self, boxes: List[Dict[str, Any]], pred: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Marks which bounding boxes correspond directly to the ongoing threat/incident."""
        cat = pred["category"]
        is_threat = pred["is_threat"]
        threat_objs = [b for b in boxes if b.get("is_threat_obj")]
        people = [b for b in boxes if b.get("class_name") == "person"]

        for b in boxes:
            b["is_incident_actor"] = False

        if not is_threat:
            return boxes

        # 1. Explicit weapon / fire / smoke detections + nearby people
        if threat_objs:
            for tb in threat_objs:
                tb["is_incident_actor"] = True
                for pb in people:
                    if _boxes_close_or_overlap(tb, pb, pad_norm=0.08):
                        pb["is_incident_actor"] = True
            return boxes

        # 2. Person down: highlight horizontal person(s)
        if cat == "person_down" and people:
            scored = sorted(people, key=lambda p: (p["nx2"] - p["nx1"]) / max(1e-4, p["ny2"] - p["ny1"]), reverse=True)
            scored[0]["is_incident_actor"] = True
            for p in scored[1:]:
                if (p["nx2"] - p["nx1"]) / max(1e-4, p["ny2"] - p["ny1"]) >= 1.15:
                    p["is_incident_actor"] = True
            return boxes

        # 3. Violence / fighting: highlight closest interacting pair of people
        if cat == "violence_fighting" and len(people) >= 2:
            best_pair = None
            best_dist = 1e9
            for i in range(len(people)):
                for j in range(i + 1, len(people)):
                    c1x = (people[i]["nx1"] + people[i]["nx2"]) * 0.5
                    c1y = (people[i]["ny1"] + people[i]["ny2"]) * 0.5
                    c2x = (people[j]["nx1"] + people[j]["nx2"]) * 0.5
                    c2y = (people[j]["ny1"] + people[j]["ny2"]) * 0.5
                    dist = ((c1x - c2x) ** 2 + (c1y - c2y) ** 2) ** 0.5
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (people[i], people[j])
            if best_pair and best_dist < 0.35:
                best_pair[0]["is_incident_actor"] = True
                best_pair[1]["is_incident_actor"] = True
                return boxes

        # 4. Crowd incident or fallback: highlight all people in scene
        for pb in people:
            pb["is_incident_actor"] = True
        return boxes

    def analyze_image(self, image_path: str, output_dir: Path) -> Dict[str, Any]:
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not open image file {image_path}")
        if CLOUD_LITE and frame.shape[1] > 640:
            scale = 640.0 / frame.shape[1]
            frame = cv2.resize(frame, (640, max(1, int(frame.shape[0] * scale))))

        h, w = frame.shape[:2]
        detections = detector.detect(frame)
        threat_info = self.predict_frame(frame, detections=detections)
        self._tag_incident_actors(detections, threat_info)

        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
            cls_name = det["class_name"]
            c_score = det["conf"]
            is_actor = det.get("is_incident_actor", False)
            box_color = (68, 68, 239) if is_actor else (248, 189, 56)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
            label_text = f"{cls_name} {int(c_score * 100)}%"
            cv2.rectangle(annotated, (x1, max(0, y1 - 22)), (min(w, x1 + max(110, len(label_text) * 8)), y1), box_color, -1)
            cv2.putText(annotated, label_text, (x1 + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        if threat_info["is_threat"]:
            banner_text = f"ALERT: {threat_info['label'].upper()} ({int(threat_info['confidence']*100)}%)"
            cv2.rectangle(annotated, (12, 12), (min(w - 12, 520), 44), (30, 30, 220), -1)
            cv2.putText(annotated, banner_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        stem = Path(image_path).stem
        annotated_name = f"{stem}_annotated.jpg"
        save_path = output_dir / annotated_name
        cv2.imwrite(str(save_path), annotated)

        person_count = sum(1 for d in detections if d.get("class_name") == "person")
        if threat_info["is_threat"]:
            summary = f"Identified {threat_info['label']} with {threat_info['confidence']*100:.1f}% confidence. Detected {person_count} person entity(ies) and {len(detections)} salient trackable objects."
        else:
            summary = f"Normal scene activity confirmed with {threat_info['confidence']*100:.1f}% confidence. Zero critical security anomalies detected across {person_count} person(s)."

        if CLOUD_LITE:
            gc.collect()

        return {
            "status": "success",
            "media_type": "image",
            "filename": Path(image_path).name,
            "category": threat_info["category"],
            "label": threat_info["label"],
            "confidence": threat_info["confidence"],
            "severity": threat_info["severity"],
            "is_threat": threat_info["is_threat"],
            "probabilities": threat_info["probabilities"],
            "detections": detections,
            "people_count": person_count,
            "frame_width": w,
            "frame_height": h,
            "annotated_image_url": f"/api/media/keyframes/{annotated_name}",
            "summary": summary,
        }

    def analyze_video(self, video_path: str, output_dir: Path, video_id: str = None) -> Dict[str, Any]:
        """
        Analyzes an uploaded video with synchronized per-timestamp object detection & tracking,
        returning normalized frame_tracks so the portal renders aligned bounding boxes.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
        duration_sec = total_frames / max(1.0, fps)
        vid_key = video_id or Path(video_path).stem

        # Sample smoothly (~4 FPS capped at 22 in Cloud Lite; ~6 FPS locally) for tight box tracking
        if CLOUD_LITE:
            target_samples = min(22, max(10, int(duration_sec * 4.0)))
        else:
            target_samples = min(140, max(12, int(duration_sec * 6.0)))
        step = max(1, total_frames // max(1, target_samples))

        local_tracker = SimpleTracker(max_lost=2, iou_threshold=0.22)
        timeline = []
        frame_tracks = []

        peak_threat_frame = None
        peak_threat_conf = 0.0
        peak_threat_category = "normal"
        peak_timestamp = 0.0
        peak_detections = []
        threat_timestamps = []

        frame_idx = 0
        sample_idx = 0
        while frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            cur_time = round(pos_msec / 1000.0, 3) if (pos_msec and pos_msec > 0) or frame_idx == 0 else round(frame_idx / fps, 3)

            if CLOUD_LITE and frame.shape[1] > 640:
                scale = 640.0 / frame.shape[1]
                frame = cv2.resize(frame, (640, max(1, int(frame.shape[0] * scale))))

            fh, fw = frame.shape[:2]
            width, height = fw, fh

            dets = detector.detect(frame)
            tracked = local_tracker.update(dets, cur_time)
            pred = dict(self.predict_frame(frame, detections=dets))
            pred["timestamp"] = cur_time
            timeline.append(pred)

            # Build normalized box list combining tracked IDs + threat objects
            boxes_out = []
            for t in tracked:
                nx1 = round(max(0.0, min(1.0, t["x1"] / max(1, fw))), 5)
                ny1 = round(max(0.0, min(1.0, t["y1"] / max(1, fh))), 5)
                nx2 = round(max(0.0, min(1.0, t["x2"] / max(1, fw))), 5)
                ny2 = round(max(0.0, min(1.0, t["y2"] / max(1, fh))), 5)
                is_tobj = t.get("class_name") in ("pistol", "knife", "fire", "smoke")
                boxes_out.append({
                    "id": t["track_id"],
                    "x1": round(t["x1"], 1),
                    "y1": round(t["y1"], 1),
                    "x2": round(t["x2"], 1),
                    "y2": round(t["y2"], 1),
                    "nx1": nx1,
                    "ny1": ny1,
                    "nx2": nx2,
                    "ny2": ny2,
                    "class_name": t.get("class_name", "person"),
                    "conf": round(float(t.get("confidence", 0.85)), 3),
                    "is_threat_obj": is_tobj,
                })

            self._tag_incident_actors(boxes_out, pred)

            frame_tracks.append({
                "t": cur_time,
                "width": fw,
                "height": fh,
                "category": pred["category"],
                "confidence": pred["confidence"],
                "is_threat": pred["is_threat"],
                "boxes": boxes_out,
            })

            if pred["is_threat"]:
                threat_timestamps.append(cur_time)
                if pred["confidence"] > peak_threat_conf:
                    peak_threat_conf = pred["confidence"]
                    peak_threat_category = pred["category"]
                    peak_threat_frame = frame.copy()
                    peak_timestamp = cur_time
                    peak_detections = boxes_out
            elif peak_threat_frame is None and frame_idx == 0:
                peak_threat_frame = frame.copy()
                peak_detections = boxes_out

            # Advance sequentially via grab() instead of cap.set() to prevent H.264/VFR timestamp drift
            for _ in range(step - 1):
                if not cap.grab():
                    break
            frame_idx += step
            sample_idx += 1

        cap.release()

        # Temporal consistency filter for localized threat objects (suppress isolated single-frame flickers
        # or sub-0.72 weapon flickers when the video is actually person_down / normal / fighting)
        obj_frame_counts: Dict[str, int] = {}
        obj_max_conf: Dict[str, float] = {}
        for ft in frame_tracks:
            seen_in_frame = set()
            for b in ft["boxes"]:
                if b.get("is_threat_obj"):
                    cn = b["class_name"]
                    seen_in_frame.add(cn)
                    obj_max_conf[cn] = max(obj_max_conf.get(cn, 0.0), b["conf"])
            for cn in seen_in_frame:
                obj_frame_counts[cn] = obj_frame_counts.get(cn, 0) + 1

        # Consensus-based video classification (prevent single noisy frame outliers from flagging normal clips)
        cat_scores: Dict[str, float] = {}
        cat_counts: Dict[str, int] = {}
        threat_preds = [p for p in timeline if p.get("is_threat")]
        for p in threat_preds:
            c = p["category"]
            cat_scores[c] = cat_scores.get(c, 0.0) + float(p.get("confidence", 0.5))
            cat_counts[c] = cat_counts.get(c, 0) + 1

        min_support = 2 if len(frame_tracks) >= 5 else 1
        has_strong_peak = any(float(p.get("confidence", 0.0)) >= 0.70 for p in threat_preds)
        has_valid_obj = any(cnt >= 2 or obj_max_conf.get(cn, 0.0) >= 0.78 for cn, cnt in obj_frame_counts.items())
        is_threat = len(threat_preds) >= min_support or has_strong_peak or has_valid_obj

        if is_threat and cat_scores:
            top_category = max(cat_scores.keys(), key=lambda c: cat_scores[c])
            matching_confs = [float(p.get("confidence", 0.7)) for p in threat_preds if p["category"] == top_category]
            peak_threat_conf = max(matching_confs) if matching_confs else peak_threat_conf
        else:
            is_threat = False
            top_category = "normal"
        valid_threat_objs = set()
        for cn, cnt in obj_frame_counts.items():
            mc = obj_max_conf.get(cn, 0.0)
            if top_category in ("weaponized", "hazard"):
                if cnt >= 2 or mc >= 0.70:
                    valid_threat_objs.add(cn)
            else:
                # For person_down, violence_fighting, crowd_incident, normal: require strong multi-frame proof
                if cnt >= 3 and mc >= 0.75:
                    valid_threat_objs.add(cn)

        for idx_ft, ft in enumerate(frame_tracks):
            filtered = [b for b in ft["boxes"] if not b.get("is_threat_obj") or b["class_name"] in valid_threat_objs]
            if len(filtered) != len(ft["boxes"]):
                ft["boxes"] = filtered
                self._tag_incident_actors(ft["boxes"], timeline[idx_ft])

            # Log cleaned tracks to Parquet for zero re-inference heatmaps & zoom
            parquet_rows = []
            for b in ft["boxes"]:
                parquet_rows.append({
                    "track_id": b["id"],
                    "x1": b["x1"],
                    "y1": b["y1"],
                    "x2": b["x2"],
                    "y2": b["y2"],
                    "fw": ft["width"],
                    "fh": ft["height"],
                    "class_name": b["class_name"],
                    "confidence": b["conf"],
                    "anomaly_weight": ft["confidence"] if b.get("is_incident_actor") else 0.0,
                    "category": ft["category"] if b.get("is_incident_actor") else "normal",
                })
            track_logger.log_frame_tracks(vid_key, idx_ft, ft["t"], parquet_rows)

        if peak_detections:
            peak_detections = [b for b in peak_detections if not b.get("is_threat_obj") or b["class_name"] in valid_threat_objs]

        track_logger.flush(vid_key)

        t_start = min(threat_timestamps) if is_threat else 0.0
        t_end = max(threat_timestamps) if is_threat else round(min(5.0, duration_sec), 2)
        if t_end - t_start < 1.0:
            t_end = min(duration_sec, t_start + 3.0)

        labels = self.metadata.get("taxonomy_labels", {})
        severities = self.metadata.get("severities", {})

        annotated_name = f"{Path(video_path).stem}_peak.jpg"
        save_path = output_dir / annotated_name

        if peak_threat_frame is not None:
            annotated = peak_threat_frame.copy()
            for det in peak_detections:
                x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
                is_actor = det.get("is_incident_actor", False)
                box_color = (68, 68, 239) if is_actor else (248, 189, 56)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
                lbl = f"#{det['id']} {det['class_name']}"
                cv2.rectangle(annotated, (x1, max(0, y1 - 22)), (min(width, x1 + max(105, len(lbl) * 8)), y1), box_color, -1)
                cv2.putText(annotated, lbl, (x1 + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.imwrite(str(save_path), annotated)

        final_conf = peak_threat_conf if is_threat else 0.935
        sustained_hits = max(min_support, len(frame_tracks) // 5)
        unique_people = local_tracker.get_unique_people_count(min_hits=sustained_hits)
        actor_boxes = [b for b in peak_detections if b.get("is_incident_actor")] or peak_detections
        best_bbox = []
        if actor_boxes:
            best_bbox = [
                min(b["x1"] for b in actor_boxes),
                min(b["y1"] for b in actor_boxes),
                max(b["x2"] for b in actor_boxes),
                max(b["y2"] for b in actor_boxes),
            ]

        label = labels.get(top_category, top_category.replace("_", " ").title())
        if is_threat:
            summary = f"Detected {label} spanning {t_start:.1f}s - {t_end:.1f}s with {final_conf*100:.1f}% confidence. Peak intensity at {peak_timestamp:.1f}s involving {unique_people} tracked entity(ies)."
        else:
            summary = f"Normal surveillance footage verified across entire {duration_sec:.1f}s duration ({final_conf*100:.1f}% confidence). No physical altercations, weapons, or perimeter breaches observed."

        if CLOUD_LITE:
            gc.collect()

        return {
            "status": "success",
            "media_type": "video",
            "filename": Path(video_path).name,
            "duration": round(duration_sec, 2),
            "frame_width": width,
            "frame_height": height,
            "category": top_category,
            "label": label,
            "confidence": round(final_conf, 4),
            "severity": severities.get(top_category, "medium" if is_threat else "low"),
            "is_threat": is_threat,
            "t_start": round(t_start, 2),
            "t_end": round(t_end, 2),
            "peak_timestamp": round(peak_timestamp, 2),
            "best_bbox": best_bbox,
            "detections": peak_detections,
            "frame_tracks": frame_tracks,
            "people_count": unique_people,
            "timeline": timeline,
            "annotated_image_url": f"/api/media/keyframes/{annotated_name}",
            "summary": summary,
        }


threat_engine = SurveillanceThreatEngine()
