import os
import re
import cv2
import time
import json
import asyncio
import threading
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, Request, UploadFile, File, Form, Header, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import (
    BASE_DIR, CLOUD_LITE, HARDWARE_PROFILE, STORAGE_DIR, KEYFRAMES_DIR, HEATMAPS_DIR, ZOOMS_DIR,
    PARQUET_DIR, SEVERITY_LEVELS
)
from .storage.db import (
    init_db, save_event, query_events_db, get_event_by_id, delete_events_for_video, get_db,
    create_user, authenticate_user, get_user_by_token, revoke_token,
    upsert_user_session, list_user_sessions, delete_user_session,
)
from .storage.vector_store import vector_store
from .storage.parquet_logger import track_logger
from .perception.detector import detector
from .perception.threat_engine import threat_engine
from .perception.tracker import SimpleTracker
from .event_engine.rules import rule_engine
from .event_engine.temporal_merger import temporal_merger
from .event_engine.calibrator import calibrator
from .vlm_verifier.vlm_runner import vlm_verifier
from .ingestion.stream_manager import stream_manager
from .chatbot.agent import chat_agent

app = FastAPI(title="Ocula Live Event Intelligence", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount media static directories
app.mount("/api/media/keyframes", StaticFiles(directory=str(KEYFRAMES_DIR)), name="keyframes")
app.mount("/api/media/heatmaps", StaticFiles(directory=str(HEATMAPS_DIR)), name="heatmaps")
app.mount("/api/media/zooms", StaticFiles(directory=str(ZOOMS_DIR)), name="zooms")
app.mount("/api/media/videos", StaticFiles(directory=str(STORAGE_DIR)), name="videos")

# Global State
tracker = SimpleTracker()
zones_config = {
    "restricted_zone": [[100, 100], [540, 100], [540, 400], [100, 400]],
    "tripwire_line": [[250, 450], [450, 450]]
}
current_video_id = "live_stream"
current_video_source = ""
live_metrics = {
    "fps": 28.5,
    "latency_ms": 38.0,
    "active_tracks": 0,
    "unique_people": 0,
    "dropped_frames": 0,
    "vram_gb": HARDWARE_PROFILE["vram_gb"],
    "hardware_tier": HARDWARE_PROFILE["tier"],
    "device_name": HARDWARE_PROFILE["name"]
}

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast_json(self, message: dict):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)

ws_manager = ConnectionManager()

# Background Processing Loop
def perception_pipeline_worker():
    global live_metrics
    frame_counter = 0
    fps_timer = time.time()

    while True:
        try:
            timestamp, frame = stream_manager.frame_queue.get(timeout=0.1)
        except Exception:
            time.sleep(0.01)
            continue

        loop_start = time.time()
        
        # 1. Detection & Tracking (Continuous real-time 25+ FPS)
        detections = detector.detect(frame)
        active_tracks = tracker.update(detections, timestamp)

        is_preanalyzed_replay = (
            stream_manager.source_type == "simulated_file"
            and (PARQUET_DIR / f"{current_video_id}_tracks.parquet").exists()
        )

        # 2. Rule Engine (Skip on looping replay of an already-analyzed upload)
        triggers = [] if is_preanalyzed_replay else rule_engine.evaluate_frame(active_tracks, zones_config, timestamp)

        # Tag tracks with anomaly weights for instant heatmap generation
        fh, fw = frame.shape[:2]
        for t in active_tracks:
            cls_n = t.get("class_name", "person")
            if cls_n in ("pistol", "knife"):
                t["category"] = "weaponized"
                t["anomaly_weight"] = t.get("confidence", 0.9)
            elif cls_n in ("fire", "smoke"):
                t["category"] = "hazard"
                t["anomaly_weight"] = t.get("confidence", 0.9)
            else:
                t["category"] = "normal"
                t["anomaly_weight"] = 0.0
            for trig in triggers:
                if t["track_id"] in trig["track_ids"]:
                    t["category"] = trig["category"]
                    t["anomaly_weight"] = trig["confidence"]

        # Log frame tracks to Parquet only for live / non-preanalyzed feeds
        if not is_preanalyzed_replay:
            track_logger.log_frame_tracks(current_video_id, frame_counter, timestamp, active_tracks)

        # 3. Temporal Debouncing & Candidate Event Lifecycle
        completed_events = [] if is_preanalyzed_replay else temporal_merger.process_triggers(triggers, timestamp, frame)

        # 4. VLM Verification & Confidence Calibration (Only wakes for candidate events!)
        for evt in completed_events:
            # VLM scene understanding
            vlm_res = vlm_verifier.verify_event(
                evt.keyframe, evt.category, evt.reason, evt.t_start, evt.t_end
            )
            # Calibrate confidence & conformal prediction
            cal_conf, needs_review = calibrator.calibrate(evt.best_confidence, vlm_res["vlm_confidence"])
            
            # Save keyframe image
            keyframe_filename = f"{evt.event_id}.jpg"
            keyframe_path = KEYFRAMES_DIR / keyframe_filename
            if evt.keyframe is not None:
                cv2.imwrite(str(keyframe_path), evt.keyframe)

            event_record = {
                "event_id": evt.event_id,
                "video_id": current_video_id,
                "camera_id": "cam_01",
                "t_start": round(evt.t_start, 2),
                "t_end": round(evt.t_end, 2),
                "category": vlm_res["verified_category"],
                "confidence": cal_conf,
                "severity": SEVERITY_LEVELS.get(vlm_res["verified_category"], "medium"),
                "needs_review": needs_review,
                "summary": vlm_res["summary"],
                "track_ids": list(evt.track_ids),
                "bbox": [int(v) for v in evt.best_bbox] if evt.best_bbox else [],
                "keyframe_path": str(keyframe_path)
            }

            # Persist into SQLite & LanceDB Vector Store
            save_event(event_record)
            vector_store.add_event(
                evt.event_id, vlm_res["summary"], current_video_id,
                vlm_res["verified_category"], evt.t_start, evt.t_end
            )

            # Broadcast incident notification to connected web clients
            asyncio.run(ws_manager.broadcast_json({
                "type": "NEW_EVENT",
                "event": event_record
            }))

        frame_counter += 1
        elapsed = (time.time() - loop_start) * 1000.0
        
        # Telemetry updates every 10 frames
        if frame_counter % 10 == 0:
            now = time.time()
            fps = 10.0 / (now - fps_timer + 1e-6)
            fps_timer = now
            live_metrics["fps"] = round(fps, 1)
            live_metrics["latency_ms"] = round(elapsed, 1)
            live_metrics["active_tracks"] = len(active_tracks)
            live_metrics["unique_people"] = tracker.get_unique_people_count()
            live_metrics["dropped_frames"] = stream_manager.dropped_frames_counter

            # Push normalized telemetry & bounding boxes for pixel-aligned portal rendering
            asyncio.run(ws_manager.broadcast_json({
                "type": "TELEMETRY",
                "metrics": live_metrics,
                "frame_w": fw,
                "frame_h": fh,
                "tracks": [
                    {
                        "id": t["track_id"],
                        "box": [t["x1"], t["y1"], t["x2"], t["y2"]],
                        "nbox": [
                            round(max(0.0, min(1.0, t["x1"] / max(1, fw))), 5),
                            round(max(0.0, min(1.0, t["y1"] / max(1, fh))), 5),
                            round(max(0.0, min(1.0, t["x2"] / max(1, fw))), 5),
                            round(max(0.0, min(1.0, t["y2"] / max(1, fh))), 5),
                        ],
                        "class": t["class_name"],
                        "conf": round(float(t.get("confidence", 0.9)), 3),
                        "dwell": round(t["dwell_time"], 1),
                        "category": t["category"],
                        "is_incident_actor": t["category"] != "normal",
                    } for t in active_tracks
                ],
                "timestamp": round(timestamp, 2)
            }))

@app.on_event("startup")
def startup_event():
    init_db()
    if not query_events_db(video_id="demo_surveillance", limit=1) and (STORAGE_DIR / "demo_surveillance.mp4").exists():
        rows = track_logger.get_tracks_rows("demo_surveillance")
        max_t = round(max((float(r.get("timestamp", 0.0)) for r in rows), default=5.1), 2)
        threat_ts = [float(r["timestamp"]) for r in rows if float(r.get("anomaly_weight", 0.0)) > 0.0]
        t_start = round(min(threat_ts), 2) if threat_ts else 0.0
        t_end = round(max(threat_ts), 2) if threat_ts else max_t
        cat = next((r.get("category") for r in rows if r.get("category") and r.get("category") != "normal"), "violence_fighting")
        demo_evt = {
            "event_id": "evt_demo_surveillance",
            "video_id": "demo_surveillance",
            "camera_id": "demo_feed",
            "t_start": t_start,
            "t_end": max(t_end, round(t_start + 1.0, 2)),
            "category": cat,
            "confidence": 0.95,
            "severity": SEVERITY_LEVELS.get(cat, "critical" if cat == "violence_fighting" else "medium"),
            "needs_review": True,
            "summary": f"Detected {cat.replace('_', ' ').title()} spanning {t_start:.1f}s - {max(t_end, t_start + 1.0):.1f}s in primary surveillance feed.",
            "bbox": [],
            "keyframe_path": "/api/media/keyframes/demo_surveillance_peak.jpg",
        }
        save_event(demo_evt)
    vector_store.sync_from_sqlite(query_events_db(limit=100))
    if os.environ.get("OCULA_CLOUD_LITE", "0") != "1":
        vlm_verifier.warm_up_async()
    # Start GPU / Vision perception worker in background thread
    worker = threading.Thread(target=perception_pipeline_worker, daemon=True)
    worker.start()

def _public_base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip() or request.url.scheme
    host = request.headers.get("x-forwarded-host", "").split(",")[0].strip() or request.headers.get("host", "")
    if host:
        return f"{proto}://{host}".rstrip("/")
    return str(request.base_url).rstrip("/")

# API Endpoints
@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
@app.api_route("/api/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok", "service": "ocula-backend"}

@app.api_route("/api/status", methods=["GET", "HEAD"])
def get_system_status():
    return {
        "status": "online",
        "system": "Ocula Live Video Event Intelligence",
        "metrics": live_metrics,
        "hardware": HARDWARE_PROFILE,
        "model_engine": "Qwen2.5-VL-3B" if vlm_verifier.has_real_vlm else "YOLO11 + MobileNetV3",
    }

@app.get("/api/events")
def list_events(category: Optional[str] = None, severity: Optional[str] = None):
    return query_events_db(category=category, severity=severity)


def _extract_bearer_token(authorization: Optional[str]) -> str:
    if not authorization:
        return ""
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return authorization.strip()


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class UserSessionUpsertRequest(BaseModel):
    session: Dict[str, Any]


@app.post("/api/auth/register")
def register_account(req: RegisterRequest):
    try:
        user_data = create_user(req.name, req.email, req.password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "status": "success",
        "user": {
            "user_id": user_data["user_id"],
            "name": user_data["name"],
            "email": user_data["email"],
        },
        "token": user_data["token"],
        "sessions": [],
    }


@app.post("/api/auth/login")
def login_account(req: LoginRequest):
    user_data = authenticate_user(req.email, req.password)
    if not user_data:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    sessions = list_user_sessions(user_data["user_id"])
    return {
        "status": "success",
        "user": {
            "user_id": user_data["user_id"],
            "name": user_data["name"],
            "email": user_data["email"],
        },
        "token": user_data["token"],
        "sessions": sessions,
    }


@app.post("/api/auth/logout")
def logout_account(authorization: Optional[str] = Header(None)):
    token = _extract_bearer_token(authorization)
    revoke_token(token)
    return {"status": "success"}


@app.get("/api/auth/me")
def get_current_account(authorization: Optional[str] = Header(None)):
    token = _extract_bearer_token(authorization)
    user = get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    sessions = list_user_sessions(user["user_id"])
    return {"status": "success", "user": user, "sessions": sessions}


@app.put("/api/user/sessions")
def save_user_session(req: UserSessionUpsertRequest, authorization: Optional[str] = Header(None)):
    token = _extract_bearer_token(authorization)
    user = get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    upsert_user_session(user["user_id"], req.session)
    return {"status": "success"}


@app.delete("/api/user/sessions/{session_id}")
def remove_user_session(session_id: str, authorization: Optional[str] = Header(None)):
    token = _extract_bearer_token(authorization)
    user = get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    delete_user_session(user["user_id"], session_id)
    return {"status": "success"}

class ChatQueryRequest(BaseModel):
    query: str
    video_id: Optional[str] = None

@app.post("/api/chat")
async def chat_query(req: ChatQueryRequest):
    vid = req.video_id
    if vid == "live_stream":
        live_img = KEYFRAMES_DIR / "live_stream_latest.jpg"
        src_path = str(live_img) if live_img.exists() else ""
        return await asyncio.to_thread(chat_agent.answer_query, req.query, video_id="live_stream", source_video_path=src_path)

    if not vid or vid.startswith("sess_") or vid == "default_stream":
        vid = current_video_id
    src_path = current_video_source
    if vid and (not src_path or Path(src_path).stem != vid):
        found_src = None
        for ext in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".jpg", ".jpeg", ".png", ".webp"):
            cand = STORAGE_DIR / f"{vid}{ext}"
            if cand.exists():
                found_src = str(cand)
                break
        if not found_src:
            cand_pk = KEYFRAMES_DIR / f"{vid}_peak.jpg"
            if cand_pk.exists():
                found_src = str(cand_pk)
        if found_src:
            src_path = found_src
    response = await asyncio.to_thread(chat_agent.answer_query, req.query, video_id=vid, source_video_path=src_path)
    return response

def _transcode_video_for_web(target_path: Path, safe_name: str):
    """Ensure uploaded footage is a browser-playable MP4 without spiking memory in Cloud Lite mode."""
    ext = target_path.suffix.lower()
    if CLOUD_LITE and ext == ".mp4":
        cap = cv2.VideoCapture(str(target_path))
        ok = cap.isOpened()
        fourcc_str = ""
        if ok:
            fc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            fourcc_str = "".join([chr((fc >> 8 * i) & 0xFF) for i in range(4)]).lower()
            ret, frame = cap.read()
            ok = bool(ret and frame is not None)
        cap.release()
        if ok and fourcc_str in ("avc1", "h264", "x264", "davc"):
            return safe_name, target_path

    mp4_name = Path(safe_name).stem + "_h264.mp4"
    dest_mp4 = STORAGE_DIR / mp4_name
    try:
        import subprocess, imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y", "-i", str(target_path),
            "-c:v", "libx264", "-preset", "ultrafast",
        ]
        if CLOUD_LITE:
            cmd.extend(["-threads", "1", "-vf", "scale='min(640,iw)':-2"])
        cmd.extend([
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an", str(dest_mp4)
        ])
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and dest_mp4.exists() and dest_mp4.stat().st_size > 0:
            return mp4_name, dest_mp4
    except Exception as e:
        print(f"[FFmpeg Transcode Exception] {e}")
    return safe_name, target_path


@app.post("/api/upload")
async def upload_video(request: Request, file: UploadFile = File(...)):
    global current_video_id, current_video_source, tracker
    base_url = _public_base_url(request)
    stream_manager.stop()
    tracker = SimpleTracker()
    base_safe = re.sub(r'[#?&%\s]+', '_', file.filename or 'upload.bin')
    safe_name = f"{int(time.time() * 1000)}_{base_safe}"
    target_path = STORAGE_DIR / safe_name
    with open(target_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    ext = Path(safe_name).suffix.lower()
    is_image = ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

    if is_image:
        # Run trained threat engine & YOLO detector on uploaded image off the event loop
        current_video_id = Path(safe_name).stem
        current_video_source = str(target_path)
        delete_events_for_video(current_video_id)
        vector_store.delete_video(current_video_id)
        analysis = await asyncio.to_thread(threat_engine.analyze_image, str(target_path), KEYFRAMES_DIR)

        # Copy annotated image to frontend/public for local dev serving
        if not CLOUD_LITE:
            try:
                import shutil
                annotated_filename = Path(analysis["annotated_image_url"]).name
                shutil.copyfile(KEYFRAMES_DIR / annotated_filename, BASE_DIR / "frontend" / "public" / annotated_filename)
                shutil.copyfile(target_path, BASE_DIR / "frontend" / "public" / safe_name)
            except Exception as e:
                print(f"[Upload Public Copy Error] {e}")

        # Register event in database
        event_id = f"evt_{int(time.time() * 1000)}"
        event_record = {
            "event_id": event_id,
            "video_id": current_video_id,
            "camera_id": "image_input",
            "t_start": 0.0,
            "t_end": 0.0,
            "category": analysis["category"],
            "confidence": analysis["confidence"],
            "severity": analysis["severity"],
            "needs_review": analysis["is_threat"],
            "summary": analysis["summary"],
            "keyframe_path": analysis["annotated_image_url"]
        }
        save_event(event_record)
        vector_store.add_event(
            event_id, analysis["summary"], current_video_id,
            analysis["category"], 0.0, 0.0
        )

        # Broadcast via WebSocket
        try:
            await ws_manager.broadcast_json({
                "type": "NEW_EVENT",
                "event": event_record
            })
            await ws_manager.broadcast_json({
                "type": "IMAGE_ANALYSIS",
                "analysis": analysis
            })
        except Exception:
            pass

        return {
            "status": "success",
            "media_type": "image",
            "video_id": current_video_id,
            "filename": safe_name,
            "image_url": f"{base_url}{analysis['annotated_image_url']}",
            "relative_url": f"/{Path(analysis['annotated_image_url']).name}",
            "analysis": analysis,
            "message": f"Image analyzed with trained surveillance neural model: {analysis['label']} ({analysis['confidence']*100:.1f}%)"
        }

    # Video Processing Flow: Ensure playable H.264 MP4 off the event loop
    playable_filename, target_path = await asyncio.to_thread(_transcode_video_for_web, target_path, safe_name)

    current_video_id = Path(playable_filename).stem
    current_video_source = str(target_path)
    track_logger.clear_video(current_video_id)
    delete_events_for_video(current_video_id)
    vector_store.delete_video(current_video_id)

    # Run trained threat engine & temporal anomaly analysis off the event loop
    analysis = await asyncio.to_thread(
        threat_engine.analyze_video, str(target_path), KEYFRAMES_DIR, video_id=current_video_id
    )

    # Register event in database
    event_id = f"evt_{int(time.time() * 1000)}"
    event_record = {
        "event_id": event_id,
        "video_id": current_video_id,
        "camera_id": "video_input",
        "t_start": analysis["t_start"],
        "t_end": analysis["t_end"],
        "category": analysis["category"],
        "confidence": analysis["confidence"],
        "severity": analysis["severity"],
        "needs_review": analysis["is_threat"],
        "summary": analysis["summary"],
        "bbox": [int(v) for v in analysis.get("best_bbox", [])],
        "keyframe_path": analysis["annotated_image_url"]
    }
    save_event(event_record)
    vector_store.add_event(
        event_id, analysis["summary"], current_video_id,
        analysis["category"], analysis["t_start"], analysis["t_end"]
    )

    # Copy to frontend/public for local dev serving
    if not CLOUD_LITE:
        try:
            import shutil
            public_dest = BASE_DIR / "frontend" / "public" / playable_filename
            shutil.copyfile(target_path, public_dest)
            peak_name = Path(analysis["annotated_image_url"]).name
            shutil.copyfile(KEYFRAMES_DIR / peak_name, BASE_DIR / "frontend" / "public" / peak_name)
        except Exception:
            pass

    # Broadcast via WebSocket without starting conflicting background simulated loop
    try:
        await ws_manager.broadcast_json({
            "type": "NEW_EVENT",
            "event": event_record
        })
        await ws_manager.broadcast_json({
            "type": "VIDEO_ANALYSIS",
            "analysis": analysis
        })
    except Exception:
        pass

    return {
        "status": "success",
        "media_type": "video",
        "video_id": current_video_id,
        "filename": playable_filename,
        "was_transcoded": bool(playable_filename != safe_name),
        "video_url": f"{base_url}/api/media/videos/{playable_filename}",
        "relative_url": f"/{playable_filename}",
        "analysis": analysis,
        "message": f"Video analyzed with trained surveillance neural model: {analysis['label']} ({analysis['confidence']*100:.1f}%)"
    }

class StreamStartRequest(BaseModel):
    source_type: str  # "simulated", "url", "webcam"
    url_or_path: Optional[str] = None

@app.post("/api/stream/start")
def start_stream(req: StreamStartRequest):
    global current_video_id, current_video_source
    if req.source_type == "url" and req.url_or_path:
        out_name = f"downloaded_{int(time.time())}.mp4"
        dest = str(STORAGE_DIR / out_name)
        ok = stream_manager.download_youtube_or_drive(req.url_or_path, dest)
        if ok:
            current_video_id = Path(out_name).stem
            current_video_source = dest
            stream_manager.start_simulated_stream(dest)
            return {"status": "success", "video_id": current_video_id, "mode": "stream_url"}
        raise HTTPException(status_code=400, detail="Failed to fetch video URL via yt-dlp/gdown")

    elif req.source_type == "simulated" and req.url_or_path:
        current_video_id = Path(req.url_or_path).stem
        current_video_source = req.url_or_path
        stream_manager.start_simulated_stream(req.url_or_path)
        return {"status": "success", "video_id": current_video_id, "mode": "simulated"}

    return {"status": "idle", "message": "Stream manager ready"}

@app.post("/api/zones")
def update_zones(zones: Dict[str, Any]):
    global zones_config
    zones_config.update(zones)
    return {"status": "success", "zones": zones_config}


@app.get("/api/tracks/{video_id}")
def get_video_tracks(video_id: str):
    global current_video_id, current_video_source
    safe_id = Path(video_id).stem
    candidate_video = None
    for ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        p = STORAGE_DIR / f"{safe_id}{ext}"
        if p.exists():
            candidate_video = p
            break

    if candidate_video is not None:
        current_video_id = safe_id
        current_video_source = str(candidate_video)

    rows = track_logger.get_tracks_rows(safe_id)
    if not rows and candidate_video is not None:
        track_logger.clear_video(safe_id)
        delete_events_for_video(safe_id)
        vector_store.delete_video(safe_id)
        analysis = threat_engine.analyze_video(str(candidate_video), KEYFRAMES_DIR, video_id=safe_id)
        event_id = f"evt_{safe_id}"
        event_record = {
            "event_id": event_id,
            "video_id": safe_id,
            "camera_id": "demo_feed",
            "t_start": analysis["t_start"],
            "t_end": analysis["t_end"],
            "category": analysis["category"],
            "confidence": analysis["confidence"],
            "severity": analysis["severity"],
            "needs_review": analysis["is_threat"],
            "summary": analysis["summary"],
            "bbox": [int(v) for v in analysis.get("best_bbox", [])],
            "keyframe_path": analysis["annotated_image_url"],
        }
        save_event(event_record)
        vector_store.add_event(
            event_id, analysis["summary"], safe_id,
            analysis["category"], analysis["t_start"], analysis["t_end"]
        )
        return {
            "video_id": safe_id,
            "frame_width": analysis["frame_width"],
            "frame_height": analysis["frame_height"],
            "frames": analysis["frame_tracks"],
            "analysis": analysis,
        }

    if not rows:
        return {"video_id": safe_id, "frame_width": 640, "frame_height": 360, "frames": []}

    fw, fh = 640, 360
    if rows[0].get("fw") and rows[0].get("fh"):
        fw = int(rows[0]["fw"])
        fh = int(rows[0]["fh"])
    elif candidate_video is not None:
        cap = cv2.VideoCapture(str(candidate_video))
        if cap.isOpened():
            fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
            cap.release()

    from collections import defaultdict
    grouped = defaultdict(list)
    for row in rows:
        grouped[float(row.get("timestamp", 0.0))].append(row)

    frames = []
    for ts in sorted(grouped.keys()):
        boxes = []
        frame_cat = "normal"
        frame_threat = False
        rfw = fw
        rfh = fh
        for row in grouped[ts]:
            rfw = int(row.get("fw") or fw)
            rfh = int(row.get("fh") or fh)
            cat = str(row.get("category", "normal"))
            is_actor = float(row.get("anomaly_weight", 0.0)) > 0.0
            if is_actor and cat != "normal":
                frame_cat = cat
                frame_threat = True
            x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
            cls_n = str(row.get("class_name", "person"))
            boxes.append({
                "id": int(row["track_id"]),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "nx1": round(max(0.0, min(1.0, x1 / max(1, rfw))), 5),
                "ny1": round(max(0.0, min(1.0, y1 / max(1, rfh))), 5),
                "nx2": round(max(0.0, min(1.0, x2 / max(1, rfw))), 5),
                "ny2": round(max(0.0, min(1.0, y2 / max(1, rfh))), 5),
                "class_name": cls_n,
                "conf": float(row.get("confidence", 0.9)),
                "category": cat,
                "is_threat_obj": cls_n in ("pistol", "knife", "fire", "smoke"),
                "is_incident_actor": is_actor,
            })
        frames.append({"t": float(ts), "width": rfw, "height": rfh, "category": frame_cat, "is_threat": frame_threat, "boxes": boxes})
    return {
        "video_id": safe_id,
        "frame_width": fw,
        "frame_height": fh,
        "frames": frames,
        "events": query_events_db(video_id=safe_id, limit=10),
    }

camera_tracker = SimpleTracker(max_lost=6, iou_threshold=0.20)
_camera_lock = threading.Lock()
_camera_streak = {"category": "normal", "count": 0}


def _analyze_camera_frame_sync(frame: np.ndarray) -> Dict[str, Any]:
    t0 = time.time()
    if frame.shape[1] > 640:
        scale = 640.0 / frame.shape[1]
        frame = cv2.resize(frame, (640, max(1, int(frame.shape[0] * scale))))
    fh, fw = frame.shape[:2]
    dets = detector.detect(frame)

    with _camera_lock:
        tracked = camera_tracker.update(dets, time.time())
        pred = dict(threat_engine.predict_frame(frame, detections=dets))
        has_real_weapon = any(d.get("is_threat_obj") and float(d.get("conf", 0.0)) >= 0.78 for d in dets)

        # Suppress single-frame noise & unconfirmed weapon/fall false alarms on live mobile/webcam
        if pred["is_threat"]:
            if pred["category"] in ("weaponized", "hazard") and not has_real_weapon and float(pred["confidence"]) < 0.88:
                pred = {"category": "normal", "label": "Normal Surveillance Activity", "confidence": 0.88, "severity": "low", "is_threat": False}
            elif pred["category"] == "person_down" and float(pred["confidence"]) < 0.82:
                pred = {"category": "normal", "label": "Normal Surveillance Activity", "confidence": 0.86, "severity": "low", "is_threat": False}

        if pred["is_threat"]:
            if _camera_streak["category"] == pred["category"]:
                _camera_streak["count"] += 1
            else:
                _camera_streak["category"] = pred["category"]
                _camera_streak["count"] = 1
            if _camera_streak["count"] < 2 and not has_real_weapon:
                pred = {"category": "normal", "label": "Normal Surveillance Activity", "confidence": 0.84, "severity": "low", "is_threat": False}
        else:
            _camera_streak["category"] = "normal"
            _camera_streak["count"] = 0

        # Save latest camera snapshot & rolling live tracks so conversational agent answers accurately on live_stream
        live_jpg = KEYFRAMES_DIR / "live_stream_latest.jpg"
        try:
            cv2.imwrite(str(live_jpg), frame)
        except Exception:
            pass

    boxes_out = []
    cam_rows = []
    for t in tracked:
        cls_n = t.get("class_name", "person")
        is_tobj = cls_n in ("pistol", "knife", "fire", "smoke") and float(t.get("confidence", 0.0)) >= 0.78
        box_entry = {
            "id": t["track_id"],
            "box": [t["x1"], t["y1"], t["x2"], t["y2"]],
            "nbox": [
                round(max(0.0, min(1.0, t["x1"] / max(1, fw))), 5),
                round(max(0.0, min(1.0, t["y1"] / max(1, fh))), 5),
                round(max(0.0, min(1.0, t["x2"] / max(1, fw))), 5),
                round(max(0.0, min(1.0, t["y2"] / max(1, fh))), 5),
            ],
            "nx1": round(max(0.0, min(1.0, t["x1"] / max(1, fw))), 5),
            "ny1": round(max(0.0, min(1.0, t["y1"] / max(1, fh))), 5),
            "nx2": round(max(0.0, min(1.0, t["x2"] / max(1, fw))), 5),
            "ny2": round(max(0.0, min(1.0, t["y2"] / max(1, fh))), 5),
            "class": cls_n,
            "class_name": cls_n,
            "conf": round(float(t.get("confidence", 0.9)), 3),
            "dwell": round(float(t.get("dwell_time", 0.0)), 1),
            "category": pred["category"] if pred["is_threat"] else "normal",
            "is_threat_obj": is_tobj,
            "is_incident_actor": False,
        }
        boxes_out.append(box_entry)

    if pred["is_threat"]:
        threat_engine._tag_incident_actors(boxes_out, pred)
    for b in boxes_out:
        b["is_incident_actor"] = bool(b.get("is_incident_actor") or b.get("is_threat_obj"))
        cam_rows.append({
            "video_id": "live_stream",
            "frame_idx": 0,
            "timestamp": 0.0,
            "track_id": b["id"],
            "x1": b["box"][0],
            "y1": b["box"][1],
            "x2": b["box"][2],
            "y2": b["box"][3],
            "fw": fw,
            "fh": fh,
            "class_name": b["class_name"],
            "confidence": b["conf"],
            "anomaly_weight": float(pred["confidence"]) if b["is_incident_actor"] else 0.0,
            "category": pred["category"] if b["is_incident_actor"] else "normal",
        })

    # Keep rolling live_stream state up to date for chat_agent queries
    track_logger.clear_video("live_stream")
    if cam_rows:
        track_logger.buffer.extend(cam_rows)
    delete_events_for_video("live_stream")
    people_cnt = sum(1 for b in boxes_out if b["class_name"] == "person")
    obj_summary = ", ".join(sorted({b["class_name"] for b in boxes_out})) or "none"
    save_event({
        "event_id": "evt_live_stream",
        "video_id": "live_stream",
        "camera_id": "device_camera",
        "t_start": 0.0,
        "t_end": 0.0,
        "category": pred["category"],
        "confidence": float(pred["confidence"]),
        "severity": pred["severity"],
        "needs_review": bool(pred["is_threat"]),
        "summary": f"Live Device Camera sees {people_cnt} person(s) and detected objects: {obj_summary}. Status: {pred['label']}.",
        "bbox": [],
        "keyframe_path": "/api/media/keyframes/live_stream_latest.jpg",
    })

    latency = round((time.time() - t0) * 1000.0, 1)
    return {
        "type": "TELEMETRY",
        "metrics": {
            "fps": round(min(30.0, 1000.0 / max(10.0, latency)), 1),
            "latency_ms": latency,
            "active_tracks": len(boxes_out),
            "unique_people": people_cnt,
            "dropped_frames": 0,
        },
        "frame_w": fw,
        "frame_h": fh,
        "analysis": {
            "category": pred["category"],
            "label": pred["label"],
            "confidence": pred["confidence"],
            "severity": pred["severity"],
            "is_threat": pred["is_threat"],
            "people_count": people_cnt,
        },
        "tracks": boxes_out,
        "timestamp": round(time.time(), 2),
    }


class CameraFrameRequest(BaseModel):
    data: str


@app.post("/api/camera/frame")
async def analyze_camera_frame_http(req: CameraFrameRequest):
    import base64
    img_bytes = base64.b64decode(req.data.split(",")[-1])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid camera frame image.")
    return await asyncio.to_thread(_analyze_camera_frame_sync, frame)


@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            packet = json.loads(data)
            if packet.get("type") == "CLIENT_FRAME":
                import base64
                img_bytes = base64.b64decode(packet["data"].split(",")[-1])
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    res = await asyncio.to_thread(_analyze_camera_frame_sync, frame)
                    await websocket.send_json(res)
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)
