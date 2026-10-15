import uuid
from typing import List, Dict, Any, Optional
import numpy as np

class CandidateEvent:
    def __init__(self, category: str, t_start: float, initial_trigger: Dict[str, Any], initial_frame: np.ndarray):
        self.event_id = f"evt_{uuid.uuid4().hex[:8]}"
        self.category = category
        self.t_start = t_start
        self.t_end = t_start
        self.track_ids = set(initial_trigger.get("track_ids", []))
        self.best_confidence = initial_trigger.get("confidence", 0.8)
        self.best_bbox = initial_trigger.get("bbox", [])
        self.keyframe = initial_frame.copy() if initial_frame is not None else None
        self.reason = initial_trigger.get("reason", "")
        self.last_seen = t_start
        self.is_active = True

    def update(self, trigger: Dict[str, Any], timestamp: float, frame: np.ndarray):
        self.t_end = timestamp
        self.last_seen = timestamp
        self.track_ids.update(trigger.get("track_ids", []))
        if trigger.get("confidence", 0) > self.best_confidence:
            self.best_confidence = trigger["confidence"]
            self.best_bbox = trigger.get("bbox", self.best_bbox)
            if frame is not None:
                self.keyframe = frame.copy()
            self.reason = trigger.get("reason", self.reason)

class TemporalEventMerger:
    """
    Temporal hysteresis debouncer to prevent frame-level event fragmentation.
    Merges continuous anomalous frames into a single cohesive incident.
    """
    def __init__(self, gap_cooldown_sec: float = 3.0, min_duration_sec: float = 1.0):
        self.gap_cooldown = gap_cooldown_sec
        self.min_duration = min_duration_sec
        self.active_events: Dict[str, CandidateEvent] = {}

    def process_triggers(
        self,
        triggers: List[Dict[str, Any]],
        timestamp: float,
        current_frame: np.ndarray
    ) -> List[CandidateEvent]:
        """
        Updates ongoing candidate events, opens new ones, and closes finished ones.
        Returns newly completed candidate events ready for VLM verification.
        """
        completed = []
        matched_categories = set()

        for trig in triggers:
            cat = trig["category"]
            matched_categories.add(cat)

            if cat in self.active_events:
                # Extend existing ongoing event
                self.active_events[cat].update(trig, timestamp, current_frame)
            else:
                # Open candidate event
                self.active_events[cat] = CandidateEvent(cat, timestamp, trig, current_frame)

        # Check for inactive events that exceeded cooldown
        to_remove = []
        for cat, evt in self.active_events.items():
            if cat not in matched_categories:
                if (timestamp - evt.last_seen) >= self.gap_cooldown:
                    evt.is_active = False
                    to_remove.append(cat)
                    # Keep if duration is at least min_duration
                    if (evt.t_end - evt.t_start) >= self.min_duration or evt.best_confidence >= 0.85:
                        completed.append(evt)

        for cat in to_remove:
            del self.active_events[cat]

        return completed

temporal_merger = TemporalEventMerger()
