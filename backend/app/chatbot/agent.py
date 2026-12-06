import os
import re
import cv2
from pathlib import Path
from typing import Dict, Any, List, Optional
from .tools import (
    tool_query_events,
    tool_get_event_at,
    tool_get_tracks_at,
    tool_semantic_search,
    tool_video_summary,
    tool_count_people,
    tool_make_heatmap,
    tool_make_zoom,
)
from ..config import CLOUD_LITE
from ..vlm_verifier.vlm_runner import vlm_verifier
from ..storage.vector_store import vector_store


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec % 60
    if sec < 60:
        return f"{rem:.1f}s ({mins:02d}:{int(rem):02d})"
    return f"{mins:02d}:{int(rem):02d}"


def _clean_label(cat: str) -> str:
    labels = {
        "normal": "Normal Activity",
        "violence_fighting": "Physical Violence / Fighting",
        "fighting": "Physical Fighting",
        "weaponized": "Weaponized Threat",
        "hazard": "Fire / Smoke Hazard",
        "person_down": "Person Down / Fall",
        "crowd_incident": "Crowd Incident",
        "suspicious_activity": "Suspicious Activity",
        "tailgating": "Tailgating",
    }
    return labels.get(cat, cat.replace("_", " ").title())


def _keyframe_url(kf_path: Optional[str]) -> Optional[str]:
    if not kf_path:
        return None
    if kf_path.startswith("/api/") or kf_path.startswith("http"):
        return kf_path
    return f"/api/media/keyframes/{Path(kf_path).name}"


def _resize_max(frame, max_dim: int = 560):
    h, w = frame.shape[:2]
    scale = min(1.0, float(max_dim) / max(h, w, 1))
    if scale < 1.0:
        return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    return frame


def _sample_video_frames(
    source_video_path: str,
    video_id: str,
    target_ts: Optional[float] = None,
    primary_event: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Extracts 1-3 clean un-annotated frames from the active clip for VLM visual inspection."""
    if not source_video_path or not os.path.exists(source_video_path):
        return []

    ext = Path(source_video_path).suffix.lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        img = cv2.imread(source_video_path)
        if img is None:
            return []
        out_p = f"/tmp/ocula_vlm_{video_id}_0.jpg"
        cv2.imwrite(out_p, _resize_max(img))
        return [out_p]

    cap = cv2.VideoCapture(source_video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if total_frames > 0 else 0.0

    if target_ts is not None:
        sample_times = [max(0.0, min(duration, target_ts))]
    elif total_frames > 0:
        t_mid = duration * 0.5
        if primary_event and primary_event.get("category") != "normal":
            t_evt = (float(primary_event.get("t_start", 0.0)) + float(primary_event.get("t_end", duration))) * 0.5
            sample_times = [max(0.0, duration * 0.15), max(0.0, min(duration, t_evt)), max(0.0, duration * 0.85)]
        else:
            sample_times = [max(0.0, duration * 0.2), t_mid, max(0.0, duration * 0.8)]
    else:
        sample_times = [0.0]

    out_paths: List[str] = []
    seen_idx = set()
    for i, t_sec in enumerate(sample_times):
        f_idx = min(max(0, total_frames - 1), int(round(t_sec * fps))) if total_frames > 0 else 0
        if f_idx in seen_idx:
            continue
        seen_idx.add(f_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        out_p = f"/tmp/ocula_vlm_{video_id}_{i}.jpg"
        cv2.imwrite(out_p, _resize_max(frame))
        out_paths.append(out_p)
    cap.release()
    return out_paths


class ConversationalAgent:
    """
    Hybrid Tool-Calling + Local VLM (Qwen2.5-VL-3B-Instruct-4bit) + LanceDB RAG Agent.
    Executes exact deterministic tools for media actions and quantitative telemetry,
    then synthesizes natural grounded visual and conversational answers locally.
    """

    def parse_timestamp(self, text: str) -> Optional[float]:
        m = re.search(r"(\d+):(\d+)(?::(\d+))?", text)
        if m:
            parts = [int(p) for p in m.groups() if p is not None]
            if len(parts) == 2:
                return float(parts[0] * 60 + parts[1])
            if len(parts) == 3:
                return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
        m2 = re.search(r"(\d+(?:\.\d+)?)\s*(?:sec|seconds|s\b)", text, re.IGNORECASE)
        if m2:
            return float(m2.group(1))
        return None

    def _get_video_events(self, video_id: str) -> List[Dict[str, Any]]:
        evts = tool_query_events(video_id=video_id)
        if not evts and video_id in ("demo_stream", "live_stream", "all", None, ""):
            evts = tool_query_events()
        return evts

    def _is_archive_query(self, q_lower: str) -> bool:
        return any(
            p in q_lower
            for p in (
                "other video",
                "other clip",
                "all video",
                "all clip",
                "previous video",
                "past incident",
                "archive",
                "history",
                "across video",
                "which video",
                "find video",
                "find clip",
                "search clip",
                "search database",
                "database",
            )
        )

    def _needs_visual_frames(self, q_lower: str, ts: Optional[float]) -> bool:
        if ts is not None:
            return True
        visual_terms = (
            "wear", "wearing", "shirt", "pants", "trouser", "jeans", "clothes", "clothing",
            "attire", "outfit", "jacket", "hoodie", "coat", "dress", "color", "colour",
            "attacker", "suspect", "victim", "assailant", "room", "furniture", "chair",
            "bed", "table", "couch", "sofa", "floor", "door", "window", "wall",
            "background", "environment", "setting", "inside", "outside", "lighting",
            "dark", "bright", "holding", "carrying", "bag", "suitcase", "object",
            "doing", "action", "posture", "standing", "sitting", "lying", "walking",
            "falling", "looking", "face", "hair", "person", "describe", "explain",
            "why", "happening", "happened", "see", "visible", "detail", "scene",
            "who", "where", "summar", "overview",
        )
        return any(w in q_lower for w in visual_terms)

    def _classify_bgr_color(self, crop) -> str:
        if crop is None or crop.size == 0:
            return "indeterminate"
        import numpy as np
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        med_h = float(np.median(hsv[:, 0]))
        med_s = float(np.median(hsv[:, 1]))
        med_v = float(np.median(hsv[:, 2]))
        if med_v < 48:
            return "black"
        if med_s < 38:
            if med_v < 95:
                return "dark gray / charcoal"
            if med_v < 175:
                return "gray"
            return "white / light"
        if med_h < 10 or med_h >= 170:
            return "dark red / maroon" if med_v < 115 else "red"
        if med_h < 22:
            return "brown / tan" if med_v < 135 else "orange"
        if med_h < 35:
            return "olive / beige" if med_v < 140 else "yellow"
        if med_h < 85:
            return "dark green" if med_v < 110 else "green"
        if med_h < 130:
            return "navy / dark blue" if med_v < 120 else "blue"
        return "purple / violet"

    def _inspect_visual_details(
        self,
        source_video_path: str,
        video_id: str,
        ts: Optional[float],
        primary_event: Optional[Dict[str, Any]],
        dur_s: float,
    ) -> str:
        if not source_video_path or not os.path.exists(source_video_path):
            return ""
        inspect_t = ts if ts is not None else (
            float(primary_event["t_start"]) if primary_event and primary_event.get("category") != "normal" else max(0.0, dur_s * 0.5)
        )
        cap = cv2.VideoCapture(source_video_path)
        if not cap.isOpened():
            return ""
        if Path(source_video_path).suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target_idx = min(max(0, total - 1), int(round(inspect_t * fps))) if total > 0 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return ""

        fh, fw = frame.shape[:2]
        mean_luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        luma_label = "low-light / dim" if mean_luma < 65 else ("brightly lit" if mean_luma > 180 else "moderately lit")

        t_snap = tool_get_tracks_at(video_id, inspect_t, window_sec=max(2.5, dur_s))
        boxes = t_snap.get("boxes", []) if t_snap.get("found") else []
        people = [b for b in boxes if b.get("class_name", "person") == "person"]
        people.sort(key=lambda b: (float(b.get("anomaly_weight", 0.0)) > 0.0, (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"]))), reverse=True)

        if not people:
            return f"Frame inspection around {inspect_t:.1f}s shows a {luma_label} scene (avg luma {mean_luma:.0f}/255), with no isolated full-body bounding box to sample clothing colors reliably."

        desc_parts = []
        for idx_p, p in enumerate(people[:2]):
            rfw = float(p.get("fw") or fw)
            rfh = float(p.get("fh") or fh)
            sx = fw / max(1.0, rfw)
            sy = fh / max(1.0, rfh)
            x1 = max(0, min(fw - 2, int(float(p["x1"]) * sx)))
            y1 = max(0, min(fh - 2, int(float(p["y1"]) * sy)))
            x2 = max(x1 + 2, min(fw, int(float(p["x2"]) * sx)))
            y2 = max(y1 + 2, min(fh, int(float(p["y2"]) * sy)))
            bw = x2 - x1
            bh = y2 - y1
            ix1 = x1 + int(bw * 0.22)
            ix2 = max(ix1 + 2, x2 - int(bw * 0.22))
            upper_crop = frame[y1 + int(bh * 0.16): y1 + int(bh * 0.52), ix1:ix2]
            lower_crop = frame[y1 + int(bh * 0.52): y1 + int(bh * 0.90), ix1:ix2]
            top_color = self._classify_bgr_color(upper_crop)
            bot_color = self._classify_bgr_color(lower_crop)
            cx_norm = ((x1 + x2) * 0.5) / max(1.0, float(fw))
            pos_txt = "left side" if cx_norm < 0.36 else ("right side" if cx_norm > 0.64 else "center")
            ar = bw / max(1.0, float(bh))
            stance = "lying horizontally" if ar >= 1.3 else ("crouching/leaning" if ar >= 0.8 else "upright/standing")
            role = "primary actor / suspect" if float(p.get("anomaly_weight", 0.0)) > 0.0 else f"person #{idx_p + 1}"
            desc_parts.append(
                f"{role} (track #{int(p.get('track_id', idx_p + 1))}) on the {pos_txt}, {stance}, appears to wear a {top_color} top/upper garment and {bot_color} lower garment"
            )

        return (
            f"Pixel appearance inspection at {t_snap.get('timestamp', round(inspect_t, 1))}s ({luma_label}, luma {mean_luma:.0f}/255): "
            + "; ".join(desc_parts)
            + "."
        )

    def _build_structured_context(
        self,
        video_id: str,
        events: List[Dict[str, Any]],
        non_normal: List[Dict[str, Any]],
        primary_event: Optional[Dict[str, Any]],
        ts: Optional[float],
        include_archive_rag: bool,
        query: str,
        source_video_path: str = "",
    ) -> Dict[str, Any]:
        summary_data = tool_video_summary(video_id)
        counts = tool_count_people(video_id)

        lines = [f"Active Video ID: {video_id}"]
        if summary_data["duration_s"] > 0:
            lines.append(f"Analyzed Duration: {summary_data['duration_s']} seconds")

        pixel_appearance = self._inspect_visual_details(
            source_video_path=source_video_path,
            video_id=video_id,
            ts=ts,
            primary_event=primary_event,
            dur_s=summary_data["duration_s"],
        ) if hasattr(self, "_inspect_visual_details") else ""

        if counts["has_tracks"]:
            lines.append(
                f"Confirmed Unique People Count: {counts['unique_people_count']} person(s) "
                f"(peak simultaneous: {counts['peak_concurrent_count']}, average per frame: {counts['avg_people_per_frame']})"
            )
            if counts["object_counts"]:
                obj_txt = ", ".join(f"{k}: {v}" for k, v in counts["object_counts"].items())
                lines.append(f"Confirmed Tracked Objects: {obj_txt}")
        else:
            lines.append("Confirmed Unique People Count: no per-frame Parquet tracks stored yet.")

        if primary_event:
            cat = primary_event["category"]
            conf_pct = int(round(float(primary_event["confidence"]) * 100))
            sev = str(primary_event.get("severity", "low")).upper()
            lines.append(
                f"Primary Classification: {_clean_label(cat)} (raw category: {cat}) | "
                f"Confidence: {conf_pct}% | Severity: {sev} | "
                f"Time Span: {_fmt_time(primary_event['t_start'])} to {_fmt_time(primary_event['t_end'])}"
            )
            lines.append(f"Event Summary: {primary_event['summary']}")
        else:
            lines.append("Primary Classification: no events logged for this video yet.")

        if non_normal:
            extra = [
                f"{_clean_label(e['category'])} ({_fmt_time(e['t_start'])}-{_fmt_time(e['t_end'])}, {int(e['confidence']*100)}%)"
                for e in non_normal[:5]
            ]
            lines.append("Flagged Security Incidents: " + "; ".join(extra))
        else:
            lines.append("Flagged Security Incidents: NONE (no threat or incident occurred; activity remained normal).")

        tracks_at = None
        near_events = []
        if ts is not None:
            tracks_at = tool_get_tracks_at(video_id, ts, window_sec=0.85)
            near_events = tool_get_event_at(ts, window_sec=3.0, video_id=video_id)
            if tracks_at["found"]:
                objs = ", ".join(tracks_at["objects"]) if tracks_at["objects"] else "none"
                lines.append(
                    f"At Timestamp {tracks_at['timestamp']}s: {tracks_at['people_count']} person(s) tracked, classes present: {objs}."
                )
            else:
                lines.append(f"At Timestamp {ts:.1f}s: no tracked bounding boxes recorded near that second.")

        rag_hits: List[Dict[str, Any]] = []
        if include_archive_rag:
            rag_hits = vector_store.search(query, limit=5)
            if rag_hits:
                lines.append("Cross-Video LanceDB Archive Matches:")
                for h in rag_hits:
                    lines.append(
                        f"- Video {h['video_id']}: {_clean_label(h['category'])} "
                        f"({_fmt_time(h['t_start'])}-{_fmt_time(h['t_end'])}, similarity {h['score']:.2f}) - {h['summary']}"
                    )
            else:
                lines.append("Cross-Video LanceDB Archive Matches: none stored yet.")

        if rag_hits and include_archive_rag:
            pass
        if pixel_appearance:
            lines.append(pixel_appearance)

        return {
            "context_text": "\n".join(lines),
            "summary_data": summary_data,
            "counts": counts,
            "tracks_at": tracks_at,
            "near_events": near_events,
            "rag_hits": rag_hits,
            "pixel_appearance": pixel_appearance,
        }

    def answer_query(self, query: str, video_id: str = "demo_stream", source_video_path: str = "") -> Dict[str, Any]:
        q_lower = query.strip().lower()
        events = self._get_video_events(video_id)
        non_normal = [e for e in events if e.get("category") != "normal"]
        primary_event = non_normal[0] if non_normal else (events[0] if events else None)

        # 1. Heatmap Video Generation Tool
        if "heatmap" in q_lower:
            if not source_video_path or not os.path.exists(source_video_path):
                return {
                    "answer": "No active video file is loaded yet for heatmap generation. Upload or start a video first.",
                    "type": "text",
                    "tool_used": "make_heatmap_video",
                }
            cat_filter = None
            for kw, cat in [
                ("weapon", "weaponized"),
                ("fight", "violence_fighting"),
                ("fall", "person_down"),
                ("person down", "person_down"),
                ("hazard", "hazard"),
                ("fire", "hazard"),
                ("crowd", "crowd_incident"),
                ("suspicious", "suspicious_activity"),
                ("tailgating", "tailgating"),
            ]:
                if kw in q_lower:
                    cat_filter = cat
                    break
            tool_make_heatmap(video_id, source_video_path, category_filter=cat_filter)
            scope = f"filtered to {_clean_label(cat_filter)}" if cat_filter else "covering all tracked activity"
            return {
                "answer": f"Generated the TURBO activity heatmap video ({scope}) from stored Parquet tracks.",
                "type": "heatmap",
                "media_url": f"/api/media/heatmaps/{video_id}_heatmap.mp4",
                "tool_used": "make_heatmap_video",
            }

        # 2. Zoom / Close-up Clip Generation Tool
        ts = self.parse_timestamp(query)
        if any(w in q_lower for w in ("zoom", "zoomed", "close up", "closeup", "crop")):
            target_event = primary_event
            if ts is not None:
                near = tool_get_event_at(ts, video_id=video_id)
                if near:
                    target_event = near[0]
            if target_event and source_video_path and os.path.exists(source_video_path):
                tool_make_zoom(target_event["event_id"], source_video_path)
                cat_lbl = _clean_label(target_event["category"])
                return {
                    "answer": f"Prepared a stabilized 16:9 CLAHE-enhanced zoom clip for {cat_lbl} starting at {_fmt_time(target_event['t_start'])}.",
                    "type": "zoom",
                    "media_url": f"/api/media/zooms/{target_event['event_id']}_zoom.mp4",
                    "event": target_event,
                    "tool_used": "make_zoom_clip",
                }
            return {
                "answer": "Could not find a loaded video event to zoom into yet.",
                "type": "text",
                "tool_used": "make_zoom_clip",
            }

        # 3. Screenshot / Peak Keyframe Request
        if ts is None and any(w in q_lower for w in ("screenshot", "keyframe", "snapshot", "picture", "photo", "show me the frame")):
            if primary_event:
                cat_lbl = _clean_label(primary_event["category"])
                return {
                    "answer": f"Here is the peak keyframe for {cat_lbl} at {_fmt_time(primary_event['t_start'])} ({int(primary_event['confidence']*100)}% confidence).",
                    "type": "event_detail",
                    "event": primary_event,
                    "keyframe_url": _keyframe_url(primary_event.get("keyframe_path")),
                    "tool_used": "get_keyframe",
                }

        # Build verified structured + RAG context
        is_archive = self._is_archive_query(q_lower)
        ctx = self._build_structured_context(
            video_id=video_id,
            events=events,
            non_normal=non_normal,
            primary_event=primary_event,
            ts=ts,
            include_archive_rag=is_archive,
            query=query,
            source_video_path=source_video_path,
        )

        # 4. Pure Quantitative / Strict Numeric & Classification Fast-Paths (100% Exact)
        if any(p in q_lower for p in ("how many", "count", "number of people", "number of person", "anyone else", "objects detected", "what objects")):
            counts = ctx["counts"]
            if counts["has_tracks"]:
                unique = counts["unique_people_count"]
                peak = counts["peak_concurrent_count"]
                avg = counts["avg_people_per_frame"]
                obj_map = counts["object_counts"]
                other_objs = [f"{k} ({v})" for k, v in obj_map.items() if k != "person"]
                if unique == 0:
                    msg = "No people were consistently tracked in this video."
                elif unique == 1 and peak == 1:
                    msg = f"There is 1 person visible in this video (tracked consistently across the clip, average {avg} per frame)."
                else:
                    msg = (
                        f"Across the analyzed clip, Ocula tracked {unique} person(s), "
                        f"with up to {peak} visible at the same time (average {avg} per frame)."
                    )
                if other_objs:
                    msg += f" Other detected objects: {', '.join(other_objs)}."
                elif "object" in q_lower or "weapon" in q_lower:
                    msg += " No weapons, bags, or fire/smoke objects were detected."
                return {"answer": msg, "type": "text", "data": counts, "tool_used": "count_people"}

        if any(p in q_lower for p in ("category", "what class", "which class", "classify", "classified", "classification", "what kind of", "what type of", "incident type", "threat level", "is this a threat", "is there an incident", "is it safe")) and not is_archive:
            if primary_event:
                cat = primary_event["category"]
                cat_lbl = _clean_label(cat)
                conf_pct = int(round(float(primary_event["confidence"]) * 100))
                sev = str(primary_event.get("severity", "low")).upper()
                if cat == "normal":
                    ans = (
                        f"This video is classified under Normal Activity (category: normal) "
                        f"with {conf_pct}% confidence and {sev} severity. No threats or abnormal incidents were detected."
                    )
                else:
                    ans = (
                        f"This video falls under {cat_lbl} (category: {cat}) "
                        f"with {conf_pct}% confidence and {sev} severity, spanning "
                        f"{_fmt_time(primary_event['t_start'])} to {_fmt_time(primary_event['t_end'])}."
                    )
                return {
                    "answer": ans,
                    "type": "event_detail",
                    "event": primary_event,
                    "keyframe_url": _keyframe_url(primary_event.get("keyframe_path")),
                    "tool_used": "query_events",
                }

        if any(p in q_lower for p in ("timestamp", "what time", "when did", "when was", "when does", "how long", "duration")) and not is_archive:
            if non_normal:
                e = non_normal[0]
                span = max(0.0, float(e["t_end"]) - float(e["t_start"]))
                ans = (
                    f"The {_clean_label(e['category'])} incident occurred from {_fmt_time(e['t_start'])} "
                    f"to {_fmt_time(e['t_end'])} (duration {span:.1f}s, {int(round(float(e['confidence'])*100))}% confidence)."
                )
                if ctx["summary_data"]["duration_s"] > 0:
                    ans += f" Total analyzed clip length is {ctx['summary_data']['duration_s']}s."
                return {
                    "answer": ans,
                    "type": "event_detail",
                    "event": e,
                    "keyframe_url": _keyframe_url(e.get("keyframe_path")),
                    "tool_used": "query_events",
                }
            if primary_event:
                return {
                    "answer": f"No threat timestamps were triggered across this {ctx['summary_data']['duration_s']}s clip; activity remained {_clean_label(primary_event['category'])}.",
                    "type": "text",
                    "tool_used": "query_events",
                }

        # 5. Vision-Language Grounded Reasoning (Local MLX Qwen2.5-VL offline OR Groq/Cloud API online)
        has_cloud_vlm_key = bool(
            os.getenv("GROQ_API_KEY", "").strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        wants_vision = ((not CLOUD_LITE) or has_cloud_vlm_key) and (not is_archive) and self._needs_visual_frames(q_lower, ts)
        sampled_frames = (
            _sample_video_frames(source_video_path, video_id, target_ts=ts, primary_event=primary_event)
            if wants_vision
            else []
        )

        llm_answer = None
        if (not CLOUD_LITE) or has_cloud_vlm_key:
            llm_answer = vlm_verifier.answer_grounded(
                query=query,
                structured_context=ctx["context_text"],
                image_paths=sampled_frames,
                max_tokens=200,
            )
        if llm_answer:
            evt_out = ctx["near_events"][0] if ctx["near_events"] else primary_event
            return {
                "answer": llm_answer,
                "type": "event_detail" if (evt_out and not is_archive) else "text",
                "event": evt_out if not is_archive else None,
                "keyframe_url": _keyframe_url(evt_out.get("keyframe_path")) if (evt_out and ts is not None) else None,
                "tool_used": ("groq-cloud+vision" if os.getenv("GROQ_API_KEY", "").strip() else "cloud-vision+rag") if (CLOUD_LITE and has_cloud_vlm_key) else ("qwen2.5-vl-3b+rag" if is_archive else ("qwen2.5-vl-3b+vision" if sampled_frames else "qwen2.5-vl-3b")),
            }

        # 6. Structured Intent-Aware Synthesis (active in Cloud Lite mode & when local VLM is absent)
        if is_archive:
            rag_hits = ctx["rag_hits"]
            if rag_hits:
                hit_lines = [
                    f"- {h['video_id']}: {_clean_label(h['category'])} ({_fmt_time(h['t_start'])} to {_fmt_time(h['t_end'])}) — {h['summary']}"
                    for h in rag_hits[:4]
                ]
                return {
                    "answer": "Matching incidents across indexed surveillance clips:\n" + "\n".join(hit_lines),
                    "type": "text",
                    "tool_used": "semantic_search",
                }
            return {
                "answer": f"No cross-video archive matches were found for '{query}'. Currently inspected clip: {video_id}.",
                "type": "text",
                "tool_used": "semantic_search",
            }

        if ts is not None:
            tracks_at = ctx["tracks_at"]
            near_events = ctx["near_events"]
            t_label = _fmt_time(ts)
            if (tracks_at and tracks_at["found"]) or near_events:
                parts = []
                if near_events:
                    e = near_events[0]
                    parts.append(
                        f"Around {t_label}, the active event is {_clean_label(e['category'])} "
                        f"({int(e['confidence']*100)}% confidence, spanning {float(e['t_start']):.1f}s to {float(e['t_end']):.1f}s)."
                    )
                if tracks_at and tracks_at["found"]:
                    objs = ", ".join(tracks_at["objects"]) if tracks_at["objects"] else "no tracked objects"
                    parts.append(f"At {tracks_at['timestamp']}s, {tracks_at['people_count']} person(s) were visible ({objs}).")
                return {"answer": " ".join(parts), "type": "text", "tool_used": "get_event_at"}
            return {"answer": f"At {t_label}, no events or tracked objects were logged near that second.", "type": "text", "tool_used": "get_event_at"}

        counts = ctx["counts"]
        sdata = ctx["summary_data"]
        dur_s = sdata.get("duration_s", 0.0)
        uniq_p = counts.get("unique_people_count", 0)
        peak_p = counts.get("peak_concurrent_count", 0)
        avg_p = counts.get("avg_people_per_frame", 0.0)
        obj_map = counts.get("object_counts", {})

        if q_lower in ("hi", "hello", "hey", "yo", "help") or any(p in q_lower for p in ("what can you", "how can you", "capabilities")):
            dur_note = f"{dur_s}s" if dur_s else "current"
            cat_note = _clean_label(primary_event["category"]) if primary_event else "Unanalyzed"
            return {
                "answer": (
                    f"Ready on {video_id} ({dur_note}, status: {cat_note}, {uniq_p} tracked person(s)). "
                    f"You can ask for people/object counts, exact timestamps, scene summary, risk/confidence score, a TURBO heatmap video, or zoom/keyframe inspection."
                ),
                "type": "text",
                "tool_used": "assistant_help",
            }

        if any(p in q_lower for p in ("risk", "severity", "confidence", "sure", "certain", "danger", "safe", "review", "alert", "threat")):
            if primary_event:
                conf_pct = int(round(float(primary_event["confidence"]) * 100))
                sev = str(primary_event.get("severity", "low")).upper()
                cat_lbl = _clean_label(primary_event["category"])
                rev = "Flagged for human verification" if primary_event.get("needs_review") else "No human review escalation required"
                return {
                    "answer": (
                        f"Assessment for {video_id}: {cat_lbl} | Severity: {sev} | Confidence: {conf_pct}%. "
                        f"{rev}. Tracked {uniq_p} person(s) across {len(non_normal)} suspicious window(s)."
                    ),
                    "type": "event_detail",
                    "event": primary_event,
                    "keyframe_url": _keyframe_url(primary_event.get("keyframe_path")),
                    "tool_used": "risk_assessment",
                }

        if any(p in q_lower for p in ("wear", "shirt", "pants", "trouser", "jeans", "clothes", "clothing", "attire", "outfit", "jacket", "hoodie", "coat", "dress", "color", "colour", "attacker", "suspect", "victim", "assailant", "posture", "stance", "light", "dark", "night", "bright", "quality", "clahe", "clear", "visible", "scene", "look", "room", "environment", "object", "bag", "car", "vehicle", "weapon", "knife", "gun", "fire", "smoke")):
            pixel_desc = ctx.get("pixel_appearance") or self._inspect_visual_details(source_video_path, video_id, ts, primary_event, dur_s)
            obj_desc = ", ".join(f"{k}: {v}" for k, v in obj_map.items()) if obj_map else "no distinct tracked objects"
            base_parts = []
            if pixel_desc:
                base_parts.append(pixel_desc)
            base_parts.append(f"Tracked objects across {video_id}: {obj_desc}.")
            if primary_event:
                base_parts.append(f"Classification: {_clean_label(primary_event['category'])} ({int(primary_event['confidence']*100)}% confidence).")
            return {
                "answer": " ".join(base_parts),
                "type": "event_detail" if primary_event else "text",
                "event": primary_event,
                "keyframe_url": _keyframe_url(primary_event.get("keyframe_path")) if primary_event else None,
                "tool_used": "pixel_visual_inspection",
            }

        if any(p in q_lower for p in ("who", "people", "person", "crowd", "anyone", "alone")):
            if counts["has_tracks"]:
                return {
                    "answer": (
                        f"Ocula tracked {uniq_p} distinct person ID(s) in {video_id}, "
                        f"with up to {peak_p} visible simultaneously (average {avg_p} per sampled frame)."
                    ),
                    "type": "text",
                    "data": counts,
                    "tool_used": "count_people",
                }

        if any(p in q_lower for p in ("summar", "overview", "chronolog", "timeline", "happen", "describ", "explain", "detail", "report", "what is", "what's")):
            parts = []
            if dur_s > 0:
                parts.append(f"Clip {video_id} spans {dur_s}s with {uniq_p} tracked person(s) (peak simultaneous: {peak_p}).")
            if obj_map:
                non_p = [f"{k} ({v})" for k, v in obj_map.items() if k != "person"]
                if non_p:
                    parts.append("Other tracked objects: " + ", ".join(non_p) + ".")
            if non_normal:
                ev_str = "; ".join(
                    f"{_clean_label(e['category'])} from {_fmt_time(e['t_start'])} to {_fmt_time(e['t_end'])} ({int(e['confidence']*100)}%)"
                    for e in non_normal[:3]
                )
                parts.append(f"Logged incident(s): {ev_str}.")
            if primary_event:
                parts.append(primary_event["summary"])
            return {
                "answer": " ".join(parts) if parts else "Analysis complete; ask about people counts, timestamps, or heatmaps.",
                "type": "event_detail" if primary_event else "text",
                "event": primary_event,
                "keyframe_url": _keyframe_url(primary_event.get("keyframe_path")) if primary_event else None,
                "tool_used": "video_summary",
            }

        if primary_event:
            return {
                "answer": (
                    f"[{video_id}] {_clean_label(primary_event['category'])} ({int(primary_event['confidence']*100)}% confidence, "
                    f"{_fmt_time(primary_event['t_start'])}–{_fmt_time(primary_event['t_end'])}), "
                    f"{uniq_p} person(s) tracked. {primary_event['summary']}"
                ),
                "type": "text",
                "tool_used": "query_events",
            }
        return {
            "answer": "No video analysis events are stored yet. Upload a video or start a camera stream first.",
            "type": "text",
            "tool_used": "query_events",
        }


chat_agent = ConversationalAgent()
