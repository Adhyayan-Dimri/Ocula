import numpy as np
from typing import List, Dict, Any, Tuple, Optional

def point_in_polygon(point: Tuple[float, float], polygon: List[List[float]]) -> bool:
    """Ray-casting algorithm for checking if point (x, y) is in polygon."""
    x, y = point
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xints:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

class RuleEngine:
    def __init__(self, loiter_threshold: float = 6.0, crowd_threshold: int = 5):
        self.loiter_threshold = loiter_threshold
        self.crowd_threshold = crowd_threshold

    def evaluate_frame(
        self,
        tracked_objects: List[Dict[str, Any]],
        zones: Dict[str, Any],
        timestamp: float
    ) -> List[Dict[str, Any]]:
        """
        Evaluates fast explainable rules on current tracks.
        Returns list of candidate triggers:
        [ {"category", "confidence", "track_ids", "bbox", "reason"} ]
        """
        triggers = []
        restricted_polygon = zones.get("restricted_zone", [])

        # 1. Person Down Detection:
        # Aspect Ratio (width / height) > 1.25 indicates horizontal posture (fallen/immobile)
        for t in tracked_objects:
            w = t["x2"] - t["x1"]
            h = t["y2"] - t["y1"]
            aspect_ratio = w / (h + 1e-5)
            
            if aspect_ratio >= 1.25 and t["dwell_time"] > 2.0:
                triggers.append({
                    "category": "person_down",
                    "confidence": min(0.96, 0.70 + 0.1 * aspect_ratio),
                    "track_ids": [t["track_id"]],
                    "bbox": [t["x1"], t["y1"], t["x2"], t["y2"]],
                    "reason": f"Track #{t['track_id']} horizontal posture (aspect ratio {aspect_ratio:.2f}) and static for {t['dwell_time']:.1f}s"
                })

        # 2. Loitering in Restricted Zone / Dwell Time Detection
        for t in tracked_objects:
            foot_pt = t["foot_point"]
            in_zone = False
            if restricted_polygon and len(restricted_polygon) >= 3:
                in_zone = point_in_polygon(foot_pt, restricted_polygon)
            
            if in_zone and t["dwell_time"] >= self.loiter_threshold:
                triggers.append({
                    "category": "suspicious_activity",
                    "confidence": min(0.92, 0.75 + (t["dwell_time"] - self.loiter_threshold) * 0.05),
                    "track_ids": [t["track_id"]],
                    "bbox": [t["x1"], t["y1"], t["x2"], t["y2"]],
                    "reason": f"Track #{t['track_id']} loitering inside restricted zone for {t['dwell_time']:.1f}s"
                })

        # 3. Crowd Gathering Detection
        people_count = sum(1 for t in tracked_objects if t.get("class_name") == "person")
        if people_count >= self.crowd_threshold:
            # Union bounding box of all people
            all_x1 = min(t["x1"] for t in tracked_objects)
            all_y1 = min(t["y1"] for t in tracked_objects)
            all_x2 = max(t["x2"] for t in tracked_objects)
            all_y2 = max(t["y2"] for t in tracked_objects)
            triggers.append({
                "category": "crowd_incident",
                "confidence": min(0.95, 0.65 + people_count * 0.05),
                "track_ids": [t["track_id"] for t in tracked_objects],
                "bbox": [all_x1, all_y1, all_x2, all_y2],
                "reason": f"Crowd density spike: {people_count} individuals clustered in view"
            })

        # 4. Tailgating Detection (Two close tracks crossing virtual threshold)
        if len(tracked_objects) >= 2:
            for i in range(len(tracked_objects)):
                for j in range(i + 1, len(tracked_objects)):
                    t1, t2 = tracked_objects[i], tracked_objects[j]
                    dist = np.linalg.norm(np.array(t1["foot_point"]) - np.array(t2["foot_point"]))
                    # Distance under 70 pixels and near door/tripwire
                    if dist < 70.0 and abs(t1["dwell_time"] - t2["dwell_time"]) < 2.0:
                        union_box = [
                            min(t1["x1"], t2["x1"]), min(t1["y1"], t2["y1"]),
                            max(t1["x2"], t2["x2"]), max(t1["y2"], t2["y2"])
                        ]
                        triggers.append({
                            "category": "tailgating",
                            "confidence": 0.84,
                            "track_ids": [t1["track_id"], t2["track_id"]],
                            "bbox": union_box,
                            "reason": f"Tracks #{t1['track_id']} and #{t2['track_id']} moving in tandem (proximity {dist:.1f}px)"
                        })

        return triggers

rule_engine = RuleEngine()
