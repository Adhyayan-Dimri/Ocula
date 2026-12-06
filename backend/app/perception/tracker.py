import numpy as np
from typing import List, Dict, Any

class SimpleTracker:
    """
    Lightweight Centroid & IoU Multi-Object Tracker (ByteTrack equivalent for edge CPU/GPU).
    Maintains persistent track IDs, velocity vectors, and dwell times.
    """
    def __init__(self, max_lost=15, iou_threshold=0.3):
        self.next_id = 1
        self.tracks = {}  # id -> {bbox, centroid, lost, first_seen, last_seen, dwell_time, trajectory}
        self.person_hits: Dict[int, int] = {}
        self.peak_concurrent_people = 0
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold

    def _compute_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou

    def update(self, detections: List[Dict[str, Any]], timestamp: float) -> List[Dict[str, Any]]:
        active_tracked = []
        det_boxes = [[d["x1"], d["y1"], d["x2"], d["y2"]] for d in detections]

        assigned_det = set()
        assigned_track = set()

        # Build candidate (track_id, d_idx) pairs ranked strictly by highest IoU / tight proximity
        candidates = []
        for track_id, t_info in self.tracks.items():
            if t_info["lost"] > 2:
                continue
            t_box = t_info["bbox"]
            t_w = max(1.0, float(t_box[2] - t_box[0]))
            t_h = max(1.0, float(t_box[3] - t_box[1]))
            t_area = t_w * t_h
            t_cx = (t_box[0] + t_box[2]) * 0.5
            t_cy = (t_box[1] + t_box[3]) * 0.5
            t_diag = max(30.0, float(np.hypot(t_w, t_h)))
            t_cls = t_info.get("class_name", "person")

            for d_idx, box in enumerate(det_boxes):
                if detections[d_idx].get("class_name", "person") != t_cls:
                    continue
                d_w = max(1.0, float(box[2] - box[0]))
                d_h = max(1.0, float(box[3] - box[1]))
                area_ratio = (d_w * d_h) / t_area
                if area_ratio < 0.40 or area_ratio > 2.5:
                    continue
                iou = self._compute_iou(t_box, box)
                if iou >= self.iou_threshold:
                    score = 1.0 + iou
                else:
                    d_cx = (box[0] + box[2]) * 0.5
                    d_cy = (box[1] + box[3]) * 0.5
                    dist = float(np.hypot(d_cx - t_cx, d_cy - t_cy))
                    max_dist = t_diag * 0.72
                    if dist <= max_dist:
                        score = 0.6 * (1.0 - dist / max_dist)
                    else:
                        continue
                candidates.append((score, track_id, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for score, track_id, d_idx in candidates:
            if track_id in assigned_track or d_idx in assigned_det:
                continue
            t_info = self.tracks[track_id]
            matched_box = det_boxes[d_idx]
            t_info["bbox"] = matched_box
            t_info["lost"] = 0
            t_info["last_seen"] = timestamp
            t_info["dwell_time"] = timestamp - t_info["first_seen"]
            t_info["trajectory"].append((
                (matched_box[0] + matched_box[2]) / 2,
                matched_box[3]
            ))
            assigned_det.add(d_idx)
            assigned_track.add(track_id)
            t_cls_name = detections[d_idx].get("class_name", "person")
            if t_cls_name == "person":
                self.person_hits[track_id] = self.person_hits.get(track_id, 0) + 1

            active_tracked.append({
                "track_id": track_id,
                "x1": matched_box[0],
                "y1": matched_box[1],
                "x2": matched_box[2],
                "y2": matched_box[3],
                "class_name": t_cls_name,
                "confidence": detections[d_idx].get("conf", 0.9),
                "dwell_time": t_info["dwell_time"],
                "foot_point": ((matched_box[0] + matched_box[2]) / 2, matched_box[3]),
                "trajectory": t_info["trajectory"]
            })

        for track_id, t_info in self.tracks.items():
            if track_id not in assigned_track:
                t_info["lost"] += 1

        # Spawn new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in assigned_det:
                box = [det["x1"], det["y1"], det["x2"], det["y2"]]
                new_id = self.next_id
                self.next_id += 1
                foot_point = ((box[0] + box[2]) / 2, box[3])
                det_cls = det.get("class_name", "person")
                if det_cls == "person":
                    self.person_hits[new_id] = 1
                self.tracks[new_id] = {
                    "bbox": box,
                    "class_name": det_cls,
                    "lost": 0,
                    "first_seen": timestamp,
                    "last_seen": timestamp,
                    "dwell_time": 0.0,
                    "trajectory": [foot_point]
                }
                active_tracked.append({
                    "track_id": new_id,
                    "x1": box[0],
                    "y1": box[1],
                    "x2": box[2],
                    "y2": box[3],
                    "class_name": det_cls,
                    "confidence": det.get("conf", 0.9),
                    "dwell_time": 0.0,
                    "foot_point": foot_point,
                    "trajectory": [foot_point]
                })

        # Track concurrent person count for accurate unique people reporting
        cur_people = sum(1 for t in active_tracked if t.get("class_name", "person") == "person")
        if cur_people > self.peak_concurrent_people:
            self.peak_concurrent_people = cur_people

        # Remove dead tracks
        dead_ids = [tid for tid, info in self.tracks.items() if info["lost"] > self.max_lost]
        for tid in dead_ids:
            del self.tracks[tid]

        return active_tracked

    def get_unique_people_count(self, min_hits: int = 2) -> int:
        confirmed = sum(1 for hits in self.person_hits.values() if hits >= max(1, int(min_hits)))
        if confirmed > 0:
            return max(confirmed, self.peak_concurrent_people)
        if self.peak_concurrent_people > 0:
            return self.peak_concurrent_people
        return len(self.person_hits)
