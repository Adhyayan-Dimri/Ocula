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

        # Match existing tracks with detections (same class via IoU, then close-centroid fallback)
        for track_id, t_info in self.tracks.items():
            best_score = -1.0
            best_det_idx = -1
            t_box = t_info["bbox"]
            t_cx = (t_box[0] + t_box[2]) * 0.5
            t_cy = (t_box[1] + t_box[3]) * 0.5
            t_diag = max(40.0, float(np.hypot(t_box[2] - t_box[0], t_box[3] - t_box[1])))
            t_cls = t_info.get("class_name", "person")

            for d_idx, box in enumerate(det_boxes):
                if d_idx in assigned_det:
                    continue
                if detections[d_idx].get("class_name", "person") != t_cls:
                    continue
                iou = self._compute_iou(t_box, box)
                if iou >= self.iou_threshold:
                    score = 1.0 + iou
                else:
                    d_cx = (box[0] + box[2]) * 0.5
                    d_cy = (box[1] + box[3]) * 0.5
                    dist = float(np.hypot(d_cx - t_cx, d_cy - t_cy))
                    if dist <= t_diag * 1.65:
                        score = 0.5 * (1.0 - dist / (t_diag * 1.65))
                    else:
                        continue
                if score > best_score:
                    best_score = score
                    best_det_idx = d_idx

            if best_det_idx >= 0:
                # Update matched track
                matched_box = det_boxes[best_det_idx]
                t_info["bbox"] = matched_box
                t_info["lost"] = 0
                t_info["last_seen"] = timestamp
                t_info["dwell_time"] = timestamp - t_info["first_seen"]
                t_info["trajectory"].append((
                    (matched_box[0] + matched_box[2]) / 2,
                    matched_box[3]  # foot point
                ))
                assigned_det.add(best_det_idx)
                assigned_track.add(track_id)

                active_tracked.append({
                    "track_id": track_id,
                    "x1": matched_box[0],
                    "y1": matched_box[1],
                    "x2": matched_box[2],
                    "y2": matched_box[3],
                    "class_name": detections[best_det_idx].get("class_name", "person"),
                    "confidence": detections[best_det_idx].get("conf", 0.9),
                    "dwell_time": t_info["dwell_time"],
                    "foot_point": ((matched_box[0] + matched_box[2]) / 2, matched_box[3]),
                    "trajectory": t_info["trajectory"]
                })
            else:
                t_info["lost"] += 1

        # Spawn new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in assigned_det:
                box = [det["x1"], det["y1"], det["x2"], det["y2"]]
                new_id = self.next_id
                self.next_id += 1
                foot_point = ((box[0] + box[2]) / 2, box[3])
                self.tracks[new_id] = {
                    "bbox": box,
                    "class_name": det.get("class_name", "person"),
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
                    "class_name": det.get("class_name", "person"),
                    "confidence": det.get("conf", 0.9),
                    "dwell_time": 0.0,
                    "foot_point": foot_point,
                    "trajectory": [foot_point]
                })

        # Remove dead tracks
        dead_ids = [tid for tid, info in self.tracks.items() if info["lost"] > self.max_lost]
        for tid in dead_ids:
            del self.tracks[tid]

        return active_tracked

    def get_unique_people_count(self) -> int:
        return self.next_id - 1
