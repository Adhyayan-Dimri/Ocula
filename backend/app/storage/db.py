import sqlite3
import json
import hashlib
import hmac
import secrets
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

    # Local User Accounts & Persistent Analysis Sessions
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS auth_tokens (
        token TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        created_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users(user_id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user_sessions (
        session_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT,
        timestamp TEXT,
        source TEXT,
        media_type TEXT,
        video_src TEXT,
        annotated_img TEXT,
        active_video_id TEXT,
        video_meta_json TEXT,
        events_json TEXT,
        messages_json TEXT,
        updated_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users(user_id)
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
    video_id: Optional[str] = None,
    limit: int = 50
) -> List[Dict[str, Any]]:
    conn = get_db()
    cursor = conn.cursor()
    
    query = "SELECT * FROM events WHERE 1=1"
    params = []
    
    if video_id and video_id != "all":
        query += " AND video_id = ?"
        params.append(video_id)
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
        
    query += " ORDER BY created_at DESC, t_start DESC LIMIT ?"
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


def delete_events_for_video(video_id: str) -> int:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def _hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 120000
    ).hex()


def create_user(name: str, email: str, password: str) -> Dict[str, Any]:
    clean_name = name.strip()
    clean_email = email.strip().lower()
    if not clean_name or not clean_email or len(password) < 4:
        raise ValueError("Name, email, and password (at least 4 characters) are required.")

    conn = get_db()
    cursor = conn.cursor()
    existing = cursor.execute("SELECT user_id FROM users WHERE email = ?", (clean_email,)).fetchone()
    if existing:
        conn.close()
        raise ValueError("An account with this email already exists.")

    user_id = f"usr_{secrets.token_hex(8)}"
    salt_hex = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt_hex)
    now = datetime.utcnow().isoformat()
    token = secrets.token_urlsafe(32)

    cursor.execute(
        "INSERT INTO users (user_id, name, email, password_hash, salt, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, clean_name, clean_email, pw_hash, salt_hex, now),
    )
    cursor.execute(
        "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)",
        (token, user_id, now),
    )
    conn.commit()
    conn.close()
    return {"user_id": user_id, "name": clean_name, "email": clean_email, "token": token}


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    clean_email = email.strip().lower()
    conn = get_db()
    cursor = conn.cursor()
    row = cursor.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
    if not row:
        conn.close()
        return None
    cand_hash = _hash_password(password, row["salt"])
    if not hmac.compare_digest(cand_hash, row["password_hash"]):
        conn.close()
        return None

    token = secrets.token_urlsafe(32)
    cursor.execute(
        "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)",
        (token, row["user_id"], datetime.utcnow().isoformat()),
    )
    conn.commit()
    user = {"user_id": row["user_id"], "name": row["name"], "email": row["email"], "token": token}
    conn.close()
    return user


def get_user_by_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    conn = get_db()
    cursor = conn.cursor()
    row = cursor.execute(
        """
        SELECT u.user_id, u.name, u.email
        FROM auth_tokens t
        JOIN users u ON u.user_id = t.user_id
        WHERE t.token = ?
        """,
        (token,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def revoke_token(token: str):
    if not token:
        return
    conn = get_db()
    conn.execute("DELETE FROM auth_tokens WHERE token = ?", (token,))
    conn.commit()
    conn.close()


def upsert_user_session(user_id: str, sess: Dict[str, Any]):
    session_id = str(sess.get("id") or "")
    if not session_id or not user_id:
        return
    conn = get_db()
    conn.execute(
        """
        INSERT OR REPLACE INTO user_sessions (
            session_id, user_id, title, timestamp, source, media_type,
            video_src, annotated_img, active_video_id, video_meta_json,
            events_json, messages_json, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            user_id,
            sess.get("title", "Analysis Session"),
            sess.get("timestamp", "Saved"),
            sess.get("source", "Uploaded Video"),
            sess.get("mediaType", "video"),
            sess.get("videoSrc", ""),
            sess.get("annotatedImg"),
            sess.get("activeVideoId"),
            json.dumps(sess.get("videoMeta") or {"width": 640, "height": 360}),
            json.dumps(sess.get("events") or []),
            json.dumps(sess.get("messages") or []),
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def list_user_sessions(user_id: str) -> List[Dict[str, Any]]:
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM user_sessions WHERE user_id = ? ORDER BY updated_at DESC",
        (user_id,),
    ).fetchall()
    conn.close()
    sessions = []
    for r in rows:
        try:
            video_meta = json.loads(r["video_meta_json"] or "{}")
        except Exception:
            video_meta = {"width": 640, "height": 360}
        try:
            events = json.loads(r["events_json"] or "[]")
        except Exception:
            events = []
        try:
            messages = json.loads(r["messages_json"] or "[]")
        except Exception:
            messages = []
        sessions.append({
            "id": r["session_id"],
            "title": r["title"],
            "timestamp": r["timestamp"] or "Saved",
            "source": r["source"] or "Uploaded Video",
            "mediaType": r["media_type"] or "video",
            "videoSrc": r["video_src"] or "",
            "annotatedImg": r["annotated_img"],
            "activeVideoId": r["active_video_id"],
            "videoTracks": [],
            "videoMeta": video_meta or {"width": 640, "height": 360},
            "events": events,
            "messages": messages,
            "isWebcamActive": False,
            "isUploading": False,
        })
    return sessions


def delete_user_session(user_id: str, session_id: str) -> int:
    conn = get_db()
    cursor = conn.execute(
        "DELETE FROM user_sessions WHERE user_id = ? AND session_id = ?",
        (user_id, session_id),
    )
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted
