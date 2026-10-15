import sqlite3
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from ..config import SQLITE_PATH

def get_db():
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()

    # Videos table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS videos (
        video_id TEXT PRIMARY KEY,
        source_type TEXT,
        source_uri TEXT,
        duration_s REAL,
        fps REAL,
        created_at TEXT
    )
    """)

    # Cameras table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cameras (
        camera_id TEXT PRIMARY KEY,
        name TEXT,
        zones_json TEXT,
        thresholds_json TEXT
    )
    """)

    # Events table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY,
        video_id TEXT,
        camera_id TEXT,
        t_start REAL,
        t_end REAL,
        category TEXT,
        confidence REAL,
        severity TEXT,
        needs_review INTEGER,
        summary TEXT,
        track_ids_json TEXT,
        keyframe_path TEXT,
        clip_path TEXT,
        zoom_clip_path TEXT,
        bbox_json TEXT,
        created_at TEXT,
        FOREIGN KEY (video_id) REFERENCES videos(video_id)
    )
    """)

    # Hierarchical summaries table (5min, 30min, whole-video)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS summaries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        video_id TEXT,
        level TEXT,
        t_start REAL,
        t_end REAL,
        text TEXT,
        created_at TEXT
    )
    """)

    # Insert default camera 1
    cursor.execute("""
    INSERT OR IGNORE INTO cameras (camera_id, name, zones_json, thresholds_json)
    VALUES (?, ?, ?, ?)
    """, (
        "cam_01",
        "Entrance Gate / Main Hall",
        json.dumps({
            "restricted_zone": [[100, 100], [500, 100], [500, 400], [100, 400]],
            "tripwire_line": [[250, 450], [450, 450]]
        }),
        json.dumps({
            "loitering_seconds": 6.0,
            "crowd_threshold": 5,
            "confidence_threshold": 0.70
        })
    ))

    conn.commit()
    conn.close()

def save_event(event_data: Dict[str, Any]):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT OR REPLACE INTO events (
        event_id, video_id, camera_id, t_start, t_end, category,
        confidence, severity, needs_review, summary, track_ids_json,
        keyframe_path, clip_path, zoom_clip_path, bbox_json, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        event_data["event_id"],
        event_data.get("video_id", "live_stream"),
        event_data.get("camera_id", "cam_01"),
        event_data["t_start"],
        event_data["t_end"],
        event_data["category"],
        event_data["confidence"],
        event_data["severity"],
        1 if event_data.get("needs_review") else 0,
        event_data["summary"],
        json.dumps(event_data.get("track_ids", [])),
        event_data.get("keyframe_path", ""),
        event_data.get("clip_path", ""),
        event_data.get("zoom_clip_path", ""),
        json.dumps(event_data.get("bbox", [])),
        datetime.utcnow().isoformat()
    ))
    conn.commit()
    conn.close()

def query_events_db(
    category: Optional[str] = None,
    camera_id: Optional[str] = None,
    time_min: Optional[float] = None,
    time_max: Optional[float] = None,
    severity: Optional[str] = None,
    limit: int = 50
) -> List[Dict[str, Any]]:
    conn = get_db()
    cursor = conn.cursor()
    
    query = "SELECT * FROM events WHERE 1=1"
    params = []
    
    if category and category != "all":
        query += " AND category = ?"
        params.append(category)
    if camera_id:
        query += " AND camera_id = ?"
        params.append(camera_id)
    if time_min is not None:
        query += " AND t_end >= ?"
        params.append(time_min)
    if time_max is not None:
        query += " AND t_start <= ?"
        params.append(time_max)
    if severity and severity != "all":
        query += " AND severity = ?"
        params.append(severity)
        
    query += " ORDER BY t_start DESC LIMIT ?"
    params.append(limit)
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    results = [dict(row) for row in rows]
    conn.close()
    return results

def get_event_by_id(event_id: str) -> Optional[Dict[str, Any]]:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM events WHERE event_id = ?", (event_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None
