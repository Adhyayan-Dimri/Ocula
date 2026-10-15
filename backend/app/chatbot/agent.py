import re
import json
from typing import Dict, Any, List
from .tools import (
    tool_query_events,
    tool_get_event_at,
    tool_semantic_search,
    tool_video_summary,
    tool_count_people,
    tool_make_heatmap,
    tool_make_zoom
)

class ConversationalAgent:
    """
    Local tool-calling chatbot agent for Ocula.
    Maps natural language questions directly to validated tools,
    preventing hallucination by constructing answers strictly from returned database rows.
    """
    def __init__(self):
        pass

    def parse_timestamp(self, text: str):
        # Match formats like 0:55, 1:12:45, 00:11, 55s
        m = re.search(r'(\d+):(\d+)(?::(\d+))?', text)
        if m:
            parts = [int(p) for p in m.groups() if p is not None]
            if len(parts) == 2:
                return parts[0] * 60 + parts[1]
            elif len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
        m2 = re.search(r'(\d+)\s*(?:sec|seconds|s\b)', text, re.IGNORECASE)
        if m2:
            return float(m2.group(1))
        return None

    def answer_query(self, query: str, video_id: str = "demo_stream", source_video_path: str = "") -> Dict[str, Any]:
        q_lower = query.lower()

        # 1. Heatmap Video Request
        if "heatmap" in q_lower:
            cat_filter = None
            for cat in ["suspicious", "fighting", "tailgating", "person_down", "crowd"]:
                if cat in q_lower:
                    cat_filter = "suspicious_activity" if cat == "suspicious" else cat
                    break
            
            heatmap_path = tool_make_heatmap(video_id, source_video_path, category_filter=cat_filter)
            return {
                "answer": f"Generated activity heatmap video with TURBO color grading highlighting all anomalous zones.",
                "type": "heatmap",
                "media_url": f"/api/media/heatmaps/{video_id}_heatmap.mp4",
                "tool_used": "make_heatmap_video"
            }

        # 2. Zoom / Incident Clip Request
        if "zoom" in q_lower or "zoomed" in q_lower:
            events = tool_query_events()
            target_event = events[0] if events else None
            ts = self.parse_timestamp(query)
            if ts is not None:
                near_events = tool_get_event_at(ts)
                if near_events:
                    target_event = near_events[0]

            if target_event:
                zoom_path = tool_make_zoom(target_event["event_id"], source_video_path)
                return {
                    "answer": f"Extracted stabilized, Kalman-smoothed 16:9 zoomed view with CLAHE color enhancement for Incident [{target_event['category'].upper()}] at {target_event['t_start']:.1f}s.",
                    "type": "zoom",
                    "media_url": f"/api/media/zooms/{target_event['event_id']}_zoom.mp4",
                    "event": target_event,
                    "tool_used": "make_zoom_clip"
                }

        # 3. Time-Based Incident Query ("what happened at 0:55")
        timestamp = self.parse_timestamp(query)
        if timestamp is not None and ("what" in q_lower or "happened" in q_lower or "at" in q_lower or "screenshot" in q_lower):
            events = tool_get_event_at(timestamp, window_sec=8.0)
            if events:
                e = events[0]
                t_str = f"{int(e['t_start'] // 60):02d}:{int(e['t_start'] % 60):02d}"
                return {
                    "answer": f"At timestamp {t_str}, Ocula detected a **{e['category'].replace('_', ' ').title()}** event (confidence: {int(e['confidence']*100)}%).\n\n**Summary:** {e['summary']}",
                    "type": "event_detail",
                    "event": e,
                    "keyframe_url": f"/api/media/keyframes/{e['keyframe_path'].split('/')[-1]}" if e.get("keyframe_path") else None,
                    "tool_used": "get_event_at"
                }
            else:
                t_str = f"{int(timestamp // 60):02d}:{int(timestamp % 60):02d}"
                return {
                    "answer": f"At {t_str}, footage indicates routine continuous activity with no anomalous threat triggers.",
                    "type": "text",
                    "tool_used": "get_event_at"
                }

        # 4. Whole Video Summary & People Count ("summarise this video", "how many people")
        if "summar" in q_lower or ("how many" in q_lower and "people" in q_lower) or "overview" in q_lower:
            summary_data = tool_video_summary(video_id)
            people_data = tool_count_people(video_id)
            
            answer_text = (
                f"**Video Intelligence Executive Report:**\n"
                f"- **Unique Individuals Observed:** {people_data['unique_people_count']} unique subjects (Peak concurrent: {people_data['peak_concurrent_count']}).\n"
                f"- **Total Security Events:** {summary_data['total_events_detected']} flagged incidents.\n"
                f"- **Suspicious Anomaly Timeline:**\n"
            )
            for evt in summary_data["events"]:
                answer_text += f"  • `[{evt['timestamp_start']}]` **{evt['category'].upper()}** (Conf: {int(evt['confidence']*100)}%): {evt['summary']}\n"

            return {
                "answer": answer_text,
                "type": "video_summary",
                "data": summary_data,
                "tool_used": "video_summary"
            }

        # 5. Semantic Vector Search ("someone with backpack", "carrying red bag")
        vector_hits = tool_semantic_search(query)
        if vector_hits and vector_hits[0]["score"] > 0.40:
            top = vector_hits[0]
            t_str = f"{int(top['t_start'] // 60):02d}:{int(top['t_start'] % 60):02d}"
            return {
                "answer": f"Found matching event via LanceDB Vector Retrieval (similarity: {top['score']:.2f}):\n- **Timestamp:** {t_str}\n- **Category:** {top['category'].title()}\n- **Summary:** {top['summary']}",
                "type": "semantic_match",
                "event": top,
                "tool_used": "semantic_search"
            }

        # 6. Structured Category Filters ("show all tailgating events")
        for cat in ["person_down", "fighting", "tailgating", "crowd_incident", "suspicious_activity"]:
            if cat.replace("_", " ") in q_lower or cat in q_lower:
                results = tool_query_events(category=cat)
                return {
                    "answer": f"Retrieved {len(results)} incidents matching category '{cat}'.",
                    "type": "event_list",
                    "events": results,
                    "tool_used": "query_events"
                }

        # Default fallback
        events = tool_query_events()
        return {
            "answer": f"I analyzed your query against the Ocula event index. Currently tracking {len(events)} events in database. You can ask for whole video summaries, timestamps (e.g. 'what happened at 0:55?'), or request heatmap/zoom video clips.",
            "type": "text",
            "tool_used": "query_events"
        }

chat_agent = ConversationalAgent()
