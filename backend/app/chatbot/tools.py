from collections import defaultdict
from typing import Dict, Any, List, Optional
from statistics import median
from ..storage.db import query_events_db, get_event_by_id
from ..storage.vector_store import vector_store
from ..storage.parquet_logger import track_logger
from ..video_processor.heatmap import generate_heatmap_video
from ..video_processor.zoom_inspector import generate_zoom_incident_clip


def tool_query_events(
    category: Optional[str] = None,
    camera_id: Optional[str] = None,
    time_min: Optional[float] = None,
    time_max: Optional[float] = None,
    severity: Optional[str] = None,
    video_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    return query_events_db(category, camera_id, time_min, time_max, severity, video_id=video_id, limit=25)


def tool_get_event_at(
    timestamp_sec: float,
    window_sec: float = 4.0,
    video_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    events = query_events_db(
        time_min=max(0.0, timestamp_sec - window_sec),
        time_max=timestamp_sec + window_sec,
        video_id=video_id,
    )
    if not events and video_id:
        # Check if any overall video event spans this timestamp
        all_vid = query_events_db(video_id=video_id, limit=20)
        events = [e for e in all_vid if float(e.get("t_start", 0)) - window_sec <= timestamp_sec <= float(e.get("t_end", 0)) + window_sec]
    return events


def tool_get_tracks_at(video_id: str, timestamp_sec: float, window_sec: float = 0.95) -> Dict[str, Any]:
    rows = track_logger.get_tracks_rows(video_id)
    if not rows:
        return {"found": False, "boxes": [], "people_count": 0, "objects": []}

    timestamps = sorted({float(r.get("timestamp", 0.0)) for r in rows})
    if not timestamps:
        return {"found": False, "boxes": [], "people_count": 0, "objects": []}

    nearest_t = min(timestamps, key=lambda t: abs(t - timestamp_sec))
    if abs(nearest_t - timestamp_sec) > window_sec:
        return {"found": False, "boxes": [], "people_count": 0, "objects": []}

    boxes = [r for r in rows if abs(float(r.get("timestamp", 0.0)) - nearest_t) < 1e-4]
    people = sum(1 for b in boxes if b.get("class_name") == "person")
    objects = sorted({str(b.get("class_name", "object")) for b in boxes})
    cats = [str(b.get("category", "normal")) for b in boxes if b.get("category") and b.get("category") != "normal"]
    return {
        "found": True,
        "timestamp": round(float(nearest_t), 2),
        "people_count": people,
        "objects": objects,
        "categories": sorted(set(cats)),
        "boxes": boxes,
    }


def tool_semantic_search(
    query_text: str,
    category: Optional[str] = None,
    video_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    hits = vector_store.search(query_text, limit=10, category_filter=category)
    if video_id and video_id != "all":
        vid_hits = [h for h in hits if h.get("video_id") == video_id]
        if vid_hits:
            hits = vid_hits

    # Hybrid keyword overlap fallback over SQLite events when sentence_transformers is absent
    stopwords = {"what", "which", "where", "when", "does", "this", "that", "with", "from", "into", "about", "video", "clip", "come", "have", "there", "were", "they", "them", "been", "could", "would", "should"}
    events = query_events_db(category=category, video_id=video_id, limit=25)
    q_tokens = {
        w.strip(".,?!'\"")
        for w in query_text.lower().split()
        if len(w.strip(".,?!'\"")) > 2 and w.strip(".,?!'\"") not in stopwords
    }
    kw_hits = []
    for e in events:
        hay = f"{e.get('category', '')} {e.get('summary', '')}".lower().replace("_", " ")
        overlap = sum(1 for tok in q_tokens if tok in hay)
        if overlap > 0:
            kw_hits.append({
                "event_id": e["event_id"],
                "video_id": e["video_id"],
                "category": e["category"],
                "t_start": float(e["t_start"]),
                "t_end": float(e["t_end"]),
                "summary": e["summary"],
                "score": min(0.95, 0.45 + 0.15 * overlap),
            })
    kw_hits.sort(key=lambda x: x["score"], reverse=True)
    if kw_hits:
        return kw_hits[:5]
    if not vector_store.table and not vector_store.in_memory_records:
        return []
    return []


def tool_video_summary(video_id: str) -> Dict[str, Any]:
    video_events = query_events_db(video_id=video_id, limit=30)

    rows = track_logger.get_tracks_rows(video_id)
    counts = tool_count_people(video_id)
    if rows:
        unique_people = counts["unique_people_count"]
        duration_s = max((float(r.get("timestamp", 0.0)) for r in rows), default=0.0)
        detected_objects = sorted(counts.get("object_counts", {}).keys()) or sorted(
            {str(r.get("class_name", "person")) for r in rows if r.get("class_name")}
        )
    else:
        unique_people = 0
        duration_s = max((float(e.get("t_end", 0)) for e in video_events), default=0.0)
        detected_objects = []

    suspicious_events = [e for e in video_events if e.get("category") != "normal"]
    event_max_t = max((float(e.get("t_end", 0)) for e in video_events), default=0.0)
    duration_s = max(duration_s, event_max_t)

    # Deduplicate identical repeated re-upload records for the same video_id
    deduped = []
    seen_keys = set()
    for e in (suspicious_events if suspicious_events else video_events):
        key = (e.get("category"), round(float(e.get("t_start", 0)), 1), round(float(e.get("t_end", 0)), 1))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(e)

    return {
        "video_id": video_id,
        "duration_s": round(duration_s, 1),
        "total_events_detected": len(video_events),
        "suspicious_events_count": len(suspicious_events),
        "unique_people_detected": unique_people,
        "detected_objects": detected_objects,
        "all_events": video_events,
        "events": [
            {
                "event_id": e["event_id"],
                "category": e["category"],
                "t_start": float(e["t_start"]),
                "t_end": float(e["t_end"]),
                "timestamp_start": f"{int(e['t_start'] // 60):02d}:{int(e['t_start'] % 60):02d}",
                "timestamp_end": f"{int(e['t_end'] // 60):02d}:{int(e['t_end'] % 60):02d}",
                "confidence": float(e["confidence"]),
                "severity": e.get("severity", "medium"),
                "summary": e["summary"],
            }
            for e in deduped[:10]
        ],
    }


def _filter_confirmed_rows(sub_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not sub_rows:
        return []
    n_total_ts = max(1, len({round(float(r.get("timestamp", 0.0)), 3) for r in sub_rows}))
    min_frames = max(3, n_total_ts // 5) if n_total_ts >= 15 else (3 if n_total_ts >= 8 else (2 if n_total_ts >= 4 else 1))
    ts_by_id = defaultdict(set)
    for r in sub_rows:
        ts_by_id[r.get("track_id")].add(round(float(r.get("timestamp", 0.0)), 3))
    valid_ids = {tid for tid, tset in ts_by_id.items() if len(tset) >= min_frames}
    if not valid_ids:
        max_len = max(len(tset) for tset in ts_by_id.values())
        valid_ids = {tid for tid, tset in ts_by_id.items() if len(tset) == max_len}
    return [r for r in sub_rows if r.get("track_id") in valid_ids]


def tool_count_people(video_id: str) -> Dict[str, Any]:
    rows = track_logger.get_tracks_rows(video_id)
    if rows:
        person_rows = [r for r in rows if r.get("class_name", "person") == "person"]
        confirmed_person_rows = _filter_confirmed_rows(person_rows)
        unique = len({r.get("track_id") for r in confirmed_person_rows}) if confirmed_person_rows else 0
        if confirmed_person_rows:
            ids_by_ts = defaultdict(set)
            for r in confirmed_person_rows:
                ids_by_ts[round(float(r.get("timestamp", 0.0)), 3)].add(r.get("track_id"))
            counts_per_ts = [len(s) for s in ids_by_ts.values()]
            peak = max(counts_per_ts)
            typical = int(round(float(median(counts_per_ts))))
            avg_people = round(sum(counts_per_ts) / len(counts_per_ts), 1)
        else:
            peak = 0
            typical = 0
            avg_people = 0.0
        object_counts = {}
        rows_by_cls = defaultdict(list)
        for r in rows:
            if r.get("class_name"):
                rows_by_cls[str(r["class_name"])].append(r)
        for cls_n, cls_rows in rows_by_cls.items():
            c_rows = _filter_confirmed_rows(cls_rows)
            if c_rows:
                object_counts[cls_n] = len({r.get("track_id") for r in c_rows})
        return {
            "video_id": video_id,
            "has_tracks": True,
            "unique_people_count": unique,
            "peak_concurrent_count": peak,
            "typical_concurrent_count": typical,
            "avg_people_per_frame": avg_people,
            "object_counts": object_counts,
        }

    return {
        "video_id": video_id,
        "has_tracks": False,
        "unique_people_count": 0,
        "peak_concurrent_count": 0,
        "typical_concurrent_count": 0,
        "avg_people_per_frame": 0.0,
        "object_counts": {},
    }


def tool_make_heatmap(video_id: str, source_path: str, category_filter: Optional[str] = None) -> str:
    return generate_heatmap_video(source_path, video_id, category_filter=category_filter)


def tool_make_zoom(event_id: str, source_path: str) -> Optional[str]:
    event = get_event_by_id(event_id)
    if not event:
        return None
    import json
    bbox = json.loads(event["bbox_json"]) if event["bbox_json"] else [100, 100, 300, 300]
    out_name = f"{event_id}_zoom.mp4"
    return generate_zoom_incident_clip(
        source_path,
        start_sec=float(event["t_start"]),
        end_sec=float(event["t_end"]),
        bbox=bbox,
        output_filename=out_name,
        enable_clahe=True,
    )
