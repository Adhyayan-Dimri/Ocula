import React, { useState, useEffect, useRef } from 'react';
import './App.css';
import StitchDotCanvas from './components/StitchDotCanvas';
import { API_BASE_URL, WS_BASE_URL, resolveMediaUrl } from './config';
import { 
  Shield, 
  Video, 
  Upload, 
  Link as LinkIcon, 
  Camera, 
  Send, 
  Flame, 
  ZoomIn, 
  Eye, 
  EyeOff, 
  FileText, 
  Sparkles, 
  Clock, 
  Activity, 
  AlertTriangle, 
  X, 
  Menu,
  Plus,
  Compass,
  ArrowUpRight,
  ChevronDown,
  User,
  LogOut,
  ArrowLeft,
  RefreshCw,
  Maximize2,
  Minimize2
} from 'lucide-react';

const DEFAULT_PRIMARY_SESSION = {
  id: "sess_primary",
  title: "Primary Surveillance Feed",
  timestamp: "Active",
  source: "Camera",
  mediaType: "video",
  videoSrc: "/demo_surveillance.mp4",
  remoteVideoUrl: "/api/media/videos/demo_surveillance.mp4",
  annotatedImg: null,
  activeVideoId: "demo_surveillance",
  videoTracks: [],
  videoMeta: { width: 640, height: 360 },
  events: [
    {
      event_id: "evt_demo_surveillance",
      category: "violence_fighting",
      t_start: 0.0,
      t_end: 5.1,
      confidence: 0.95,
      severity: "critical",
      summary: "Physical confrontation detected across primary surveillance feed spanning 0.0s to 5.1s."
    }
  ],
  messages: [
    {
      sender: "bot",
      text: "Hello, Operator. Ocula is actively analyzing the video feed with local Qwen2.5-VL and LanceDB RAG. Ask about people counts, categories, timestamps, visual details, or activity heatmaps."
    }
  ],
  isWebcamActive: false,
  isUploading: false,
};

export default function App() {
  // Multi-session state: null for Home Prompt View, or active session ID in sessionList
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [showSystemIntel, setShowSystemIntel] = useState(false);
  const [sessionList, setSessionList] = useState([DEFAULT_PRIMARY_SESSION]);

  // Derived per-session state so each analysis keeps its own video, boxes, events, and chat
  const activeSession = sessionList.find((s) => s.id === activeSessionId) || null;
  const mediaType = activeSession?.mediaType ?? 'video';
  const annotatedImg = activeSession?.annotatedImg ?? null;
  const videoSrc = activeSession?.videoSrc ?? '/demo_surveillance.mp4';
  const activeVideoId = activeSession?.activeVideoId ?? null;
  const videoTracks = activeSession?.videoTracks ?? [];
  const videoMeta = activeSession?.videoMeta ?? { width: 640, height: 360 };
  const events = activeSession?.events ?? [];
  const messages = activeSession?.messages ?? [];
  const isWebcamActive = activeSession?.isWebcamActive ?? false;
  const isUploading = activeSession?.isUploading ?? false;

  // Telemetry (Populated dynamically from backend /api/status)
  const [telemetry, setTelemetry] = useState({
    fps: 28.4,
    latency_ms: 38.0,
    active_tracks: 0,
    unique_people: 0,
    dropped_frames: 0,
    vram_gb: 0,
    device: "Local Edge Runtime",
    modelEngine: "Qwen2.5-VL-3B"
  });

  useEffect(() => {
    fetch(`${API_BASE_URL}/api/status`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!data) return;
        setTelemetry((prev) => ({
          ...prev,
          fps: data.metrics?.fps ?? prev.fps,
          latency_ms: data.metrics?.latency_ms ?? prev.latency_ms,
          device: data.hardware?.name || prev.device,
          vram_gb: data.hardware?.vram_gb ?? prev.vram_gb,
          modelEngine: data.model_engine || prev.modelEngine,
        }));
      })
      .catch(() => {});
  }, []);

  const [liveTracks, setLiveTracks] = useState([]);
  const [showBBoxes, setShowBBoxes] = useState(true);
  const [claheGrade, setClaheGrade] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isVideoBuffering, setIsVideoBuffering] = useState(false);
  const [videoBufferPct, setVideoBufferPct] = useState(0);
  const [uploadStage, setUploadStage] = useState({ active: false, phase: 'uploading', pct: 0, label: '' });
  const [liveCameraStatus, setLiveCameraStatus] = useState(null);
  const [cameraFacing, setCameraFacing] = useState('environment'); // 'environment' (rear) | 'user' (front)

  // Home Prompt States
  const [homePrompt, setHomePrompt] = useState('');
  const [showLinkInput, setShowLinkInput] = useState(false);
  const [pastedUrl, setPastedUrl] = useState('');

  // Conversational Query State
  const [chatInput, setChatInput] = useState('');
  const [isQuerying, setIsQuerying] = useState(false);

  // Modals: 'privacy' | 'terms' | 'zoom'
  const [modalType, setModalType] = useState(null);
  // Dedicated full-stage Account view: null | 'auth' | 'profile'
  const [accountView, setAccountView] = useState(null);

  // Account & Persistent Session History State
  const [currentUser, setCurrentUser] = useState(null);
  const [authToken, setAuthToken] = useState(() => {
    try {
      return localStorage.getItem('ocula_auth_token') || '';
    } catch {
      return '';
    }
  });
  const [authMode, setAuthMode] = useState('login');
  const [authForm, setAuthForm] = useState({ name: '', email: '', password: '' });
  const [showAuthPassword, setShowAuthPassword] = useState(false);
  const [authError, setAuthError] = useState('');
  const [isAuthBusy, setIsAuthBusy] = useState(false);
  const [isProfileMenuOpen, setIsProfileMenuOpen] = useState(false);

  // DOM Refs
  const videoStageRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const wsRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const fileInputRef = useRef(null);
  const chatEndRef = useRef(null);
  const profileMenuRef = useRef(null);
  const waitingTimerRef = useRef(null);
  const activeVideoIdRef = useRef(activeVideoId);
  activeVideoIdRef.current = activeVideoId;
  const authTokenRef = useRef(authToken);
  authTokenRef.current = authToken;
  const sessionsRef = useRef(sessionList);
  sessionsRef.current = sessionList;

  const getInitials = (name) => {
    const parts = (name || 'U').trim().split(/\s+/).filter(Boolean);
    if (parts.length >= 2) {
      return (parts[0][0] + parts[1][0]).toUpperCase();
    }
    return (parts[0]?.[0] || 'U').toUpperCase();
  };

  useEffect(() => {
    if (!isProfileMenuOpen) return;
    const onPointerDown = (e) => {
      if (profileMenuRef.current && !profileMenuRef.current.contains(e.target)) {
        setIsProfileMenuOpen(false);
      }
    };
    const onKeyDown = (e) => {
      if (e.key === 'Escape') setIsProfileMenuOpen(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [isProfileMenuOpen]);

  const persistSessionToServer = (sess) => {
    const token = authTokenRef.current;
    if (!token || !sess || !sess.id) return;
    const { videoTracks: _omitTracks, fallbackBlobUrl: _omitBlob, ...serializable } = sess;
    if (typeof serializable.videoSrc === 'string' && serializable.videoSrc.startsWith('blob:')) {
      serializable.videoSrc = serializable.remoteVideoUrl || '';
    }
    if (typeof serializable.annotatedImg === 'string' && serializable.annotatedImg.startsWith('blob:')) {
      serializable.annotatedImg = null;
    }
    fetch(`${API_BASE_URL}/api/user/sessions`, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ session: serializable }),
    }).catch(() => {});
  };

  // Hydrate authenticated user + their persisted chats/analyses on page load.
  // Guest (logged-out) sessions are intentionally never stored across reloads.
  useEffect(() => {
    const token = authTokenRef.current;
    if (!token) return;
    let cancelled = false;
    fetch(`${API_BASE_URL}/api/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (cancelled) return;
        if (data && data.user) {
          setCurrentUser(data.user);
          const restored = Array.isArray(data.sessions) && data.sessions.length > 0
            ? data.sessions
            : [DEFAULT_PRIMARY_SESSION];
          sessionsRef.current = restored;
          setSessionList(restored);
        } else {
          try {
            localStorage.removeItem('ocula_auth_token');
          } catch {}
          authTokenRef.current = '';
          setAuthToken('');
          setCurrentUser(null);
        }
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, []);

  const handleAuthSubmit = async (e) => {
    e.preventDefault();
    setAuthError('');
    setIsAuthBusy(true);
    const endpoint = authMode === 'register' ? '/api/auth/register' : '/api/auth/login';
    const bodyPayload = authMode === 'register'
      ? { name: authForm.name, email: authForm.email, password: authForm.password }
      : { email: authForm.email, password: authForm.password };

    try {
      const res = await fetch(`${API_BASE_URL}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
      });
      const data = await res.json();
      if (!res.ok) {
        setAuthError(data.detail || 'Authentication failed.');
        return;
      }
      try {
        localStorage.setItem('ocula_auth_token', data.token);
      } catch {}
      authTokenRef.current = data.token;
      setAuthToken(data.token);
      setCurrentUser(data.user);

      const userSessions = Array.isArray(data.sessions) && data.sessions.length > 0
        ? data.sessions
        : [DEFAULT_PRIMARY_SESSION];
      sessionsRef.current = userSessions;
      setSessionList(userSessions);
      setActiveSessionId(null);
      setLiveTracks([]);
      setAuthForm({ name: '', email: '', password: '' });
      setAccountView(null);
      setModalType(null);
    } catch (err) {
      setAuthError('Unable to reach Ocula backend server.');
    } finally {
      setIsAuthBusy(false);
    }
  };

  const handleLogout = async () => {
    const token = authTokenRef.current;
    if (token) {
      fetch(`${API_BASE_URL}/api/auth/logout`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
      }).catch(() => {});
    }
    try {
      localStorage.removeItem('ocula_auth_token');
    } catch {}
    authTokenRef.current = '';
    setAuthToken('');
    setCurrentUser(null);
    sessionsRef.current = [DEFAULT_PRIMARY_SESSION];
    setSessionList([DEFAULT_PRIMARY_SESSION]);
    setActiveSessionId(null);
    setLiveTracks([]);
    setChatInput('');
    setAccountView(null);
    setIsProfileMenuOpen(false);
    setModalType(null);
  };

  const updateSession = (sessionId, updater, { persist = true } = {}) => {
    const nextList = sessionsRef.current.map((sess) => {
      if (sess.id !== sessionId) return sess;
      const patch = typeof updater === 'function' ? updater(sess) : updater;
      const updated = { ...sess, ...patch };
      if (persist) {
        persistSessionToServer(updated);
      }
      return updated;
    });
    sessionsRef.current = nextList;
    setSessionList(nextList);
  };

  const createNewSession = ({
    id = `sess_${Date.now()}`,
    title,
    source,
    mediaType: mType = 'video',
    videoSrc: src = '',
    annotatedImg: img = null,
    fallbackBlobUrl: blobSrc = '',
    remoteVideoUrl: remoteSrc = '',
    activeVideoId: vid = null,
    events: evts = [],
    messages: msgs = [
      {
        sender: "bot",
        text: "Hello, Operator. Ocula is ready on this analysis session. Ask about people counts, categories, timestamps, visual details, or heatmaps."
      }
    ],
    isWebcamActive: webcam = false,
    isUploading: uploading = false,
  }) => {
    const newSess = {
      id,
      title,
      timestamp: "Just now",
      source,
      mediaType: mType,
      videoSrc: src,
      annotatedImg: img,
      fallbackBlobUrl: blobSrc,
      remoteVideoUrl: remoteSrc,
      activeVideoId: vid,
      videoTracks: [],
      videoMeta: { width: 640, height: 360 },
      events: evts,
      messages: msgs,
      isWebcamActive: webcam,
      isUploading: uploading,
    };
    const nextList = [newSess, ...sessionsRef.current];
    sessionsRef.current = nextList;
    setSessionList(nextList);
    setActiveSessionId(newSess.id);
    if (!uploading) {
      persistSessionToServer(newSess);
    }
    return newSess;
  };

  const stopCameraStream = () => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject = null;
    }
  };

  const applyTelemetryPacket = (data) => {
    if (!data || data.type !== 'TELEMETRY') return;
    setTelemetry(prev => ({
      ...prev,
      fps: data.metrics?.fps || prev.fps,
      latency_ms: data.metrics?.latency_ms || prev.latency_ms,
      active_tracks: data.metrics?.active_tracks ?? prev.active_tracks,
      unique_people: data.metrics?.unique_people ?? prev.unique_people,
      dropped_frames: data.metrics?.dropped_frames ?? prev.dropped_frames
    }));
    if (data.analysis) {
      setLiveCameraStatus(data.analysis);
    }
    if (Array.isArray(data.tracks)) {
      const fw = data.frame_w || 640;
      const fh = data.frame_h || 360;
      setLiveTracks(
        data.tracks.map((t) => {
          const nbox = t.nbox || [
            (t.box?.[0] || 0) / fw,
            (t.box?.[1] || 0) / fh,
            (t.box?.[2] || 0) / fw,
            (t.box?.[3] || 0) / fh,
          ];
          return {
            id: t.id,
            nx1: nbox[0],
            ny1: nbox[1],
            nx2: nbox[2],
            ny2: nbox[3],
            class_name: t.class || t.class_name || 'person',
            conf: t.conf ?? 0.9,
            category: t.category || 'normal',
            is_incident_actor: Boolean(t.is_incident_actor || (t.category && t.category !== 'normal')),
            is_threat_obj: Boolean(t.is_threat_obj || ['pistol', 'knife', 'fire', 'smoke'].includes(t.class || t.class_name)),
          };
        })
      );
    }
  };

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement || document.webkitFullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    document.addEventListener('webkitfullscreenchange', onFsChange);
    return () => {
      document.removeEventListener('fullscreenchange', onFsChange);
      document.removeEventListener('webkitfullscreenchange', onFsChange);
    };
  }, []);

  const toggleStageFullscreen = () => {
    const stageEl = videoStageRef.current;
    const vidEl = videoRef.current;
    const fsActive = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
    if (fsActive) {
      if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
      else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
      return;
    }
    if (stageEl?.requestFullscreen) {
      stageEl.requestFullscreen().catch(() => {
        vidEl?.webkitEnterFullscreen?.();
      });
    } else if (stageEl?.webkitRequestFullscreen) {
      stageEl.webkitRequestFullscreen();
    } else if (vidEl?.webkitEnterFullscreen) {
      vidEl.webkitEnterFullscreen();
    }
  };

  const startNewAnalysis = () => {
    stopCameraStream();
    setAccountView(null);
    setActiveSessionId(null);
    setLiveTracks([]);
    setHomePrompt('');
    setShowLinkInput(false);
    setPastedUrl('');
    setChatInput('');
    setIsDrawerOpen(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const selectSession = (sessionId) => {
    stopCameraStream();
    setAccountView(null);
    setActiveSessionId(sessionId);
    setLiveTracks([]);
    setChatInput('');
    setIsDrawerOpen(false);
  };

  const deleteSession = (e, sessionId) => {
    e.stopPropagation();
    const nextList = sessionsRef.current.filter((s) => s.id !== sessionId);
    sessionsRef.current = nextList;
    setSessionList(nextList);
    if (authTokenRef.current) {
      fetch(`${API_BASE_URL}/api/user/sessions/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        headers: { Authorization: `Bearer ${authTokenRef.current}` },
      }).catch(() => {});
    }
    if (activeSessionId === sessionId) {
      setActiveSessionId(null);
      setLiveTracks([]);
      setChatInput('');
    }
  };

  useEffect(() => {
    return () => {
      stopCameraStream();
    };
  }, []);

  // WebSocket Live Stream Connection
  useEffect(() => {
    let ws;
    try {
      ws = new WebSocket(`${WS_BASE_URL}/ws/live`);
      wsRef.current = ws;

      ws.onmessage = (e) => {
        try {
          const data = JSON.parse(e.data);
          if (data.type === 'TELEMETRY') {
            applyTelemetryPacket(data);
          } else if (data.type === 'NEW_EVENT' || data.type === 'EVENT_TRIGGER') {
            const evt = data.event;
            if (evt && evt.video_id) {
              setSessionList((prev) =>
                prev.map((sess) => {
                  if (sess.activeVideoId !== evt.video_id) return sess;
                  const exists = sess.events.some((e) => e.event_id === evt.event_id);
                  if (exists) return sess;
                  return { ...sess, events: [evt, ...sess.events.slice(0, 19)] };
                })
              );
            }
          }
        } catch (err) {
          console.error("WS Parse error", err);
        }
      };
    } catch (e) {
      console.warn("WebSocket backend unavailable, operating in standalone browser mode.");
    }

    return () => {
      if (ws) ws.close();
    };
  }, []);

  // Auto-load synced bounding box tracks when viewing a pre-loaded/default video feed
  useEffect(() => {
    if (!activeSession || isWebcamActive || mediaType !== 'video' || !videoSrc || videoSrc.startsWith('blob:') || videoTracks.length > 0) {
      return;
    }
    const targetSessionId = activeSession.id;
    const cleanName = videoSrc.split('/').pop().split('?')[0];
    const vidStem = activeVideoId || cleanName.replace(/\.[^/.]+$/, '');
    if (!vidStem) return;
    let cancelled = false;
    let retryTimer = null;

    const loadTracks = (attempt = 0) => {
      const retryDelays = [2500, 5000, 8000, 12000, 15000];
      fetch(`${API_BASE_URL}/api/tracks/${encodeURIComponent(vidStem)}`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (cancelled) return;
          if (!data || !Array.isArray(data.frames) || data.frames.length === 0) {
            if (attempt < retryDelays.length) {
              retryTimer = setTimeout(() => loadTracks(attempt + 1), retryDelays[attempt]);
            }
            return;
          }
          const patch = {
            videoTracks: data.frames,
          };
          if (data.video_id) {
            patch.activeVideoId = data.video_id;
          }
          if (data.frame_width && data.frame_height) {
            patch.videoMeta = { width: data.frame_width, height: data.frame_height };
          }
          if (data.analysis) {
            const ana = data.analysis;
            patch.events = [{
              event_id: `evt_${Date.now()}`,
              category: ana.category,
              t_start: ana.t_start || 0.0,
              t_end: ana.t_end || 0.0,
              confidence: ana.confidence,
              severity: ana.severity,
              summary: ana.summary,
            }];
          } else if (Array.isArray(data.events) && data.events.length > 0) {
            patch.events = data.events;
          }
          updateSession(targetSessionId, patch, { persist: false });
        })
        .catch(() => {
          if (!cancelled && attempt < 2) {
            retryTimer = setTimeout(() => loadTracks(attempt + 1), 4000);
          }
        });
    };

    loadTracks(0);
    return () => {
      cancelled = true;
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, [activeSession?.id, activeVideoId, isWebcamActive, mediaType, videoSrc, videoTracks.length]);

  // Track actual <video> readiness so initial load / remote stream buffering shows a sleek loading bar instead of a grey box
  useEffect(() => {
    if (waitingTimerRef.current) {
      clearTimeout(waitingTimerRef.current);
      waitingTimerRef.current = null;
    }
    if (!activeSession || mediaType !== 'video' || isWebcamActive) {
      setIsVideoBuffering(false);
      setVideoBufferPct(0);
      return;
    }
    const videoEl = videoRef.current;
    if (videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      setIsVideoBuffering(false);
      setVideoBufferPct(100);
    } else {
      setIsVideoBuffering(true);
      setVideoBufferPct((prev) => (prev > 12 && prev < 95 ? prev : 14));
    }
  }, [activeSession?.id, mediaType, isWebcamActive, videoSrc]);

  // Animate smooth progress crawl while waiting on remote stream buffering or neural server processing
  useEffect(() => {
    if (!isUploading && !isVideoBuffering) return;
    const id = setInterval(() => {
      if (isUploading) {
        setUploadStage((prev) => {
          if (!prev.active || prev.phase !== 'analyzing' || prev.pct >= 93) return prev;
          return { ...prev, pct: Math.min(93, prev.pct + 2.5) };
        });
      }
      if (isVideoBuffering) {
        setVideoBufferPct((prev) => (prev >= 88 ? prev : Math.min(88, Math.max(14, prev + 3.5))));
      }
    }, 260);
    return () => clearInterval(id);
  }, [isUploading, isVideoBuffering]);

  // Smooth auto-scroll to newest chat message or response
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages.length, isQuerying, activeSessionId]);

  // Synchronized, Aspect-Ratio-Exact Canvas Bounding Box Painter
  useEffect(() => {
    let animId;

    const getBoxesForTime = (curTime) => {
      if (isWebcamActive || videoTracks.length === 0) {
        return { boxes: liveTracks, frameCat: 'normal', frameIsThreat: false };
      }

      // Binary search for bracketing frames around video.currentTime
      let lo = 0;
      let hi = videoTracks.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (videoTracks[mid].t < curTime) lo = mid + 1;
        else hi = mid;
      }

      const nextFrame = videoTracks[lo];
      const prevFrame = lo > 0 ? videoTracks[lo - 1] : nextFrame;

      // Pick nearest frame within tolerance
      const distPrev = Math.abs(curTime - prevFrame.t);
      const distNext = Math.abs(nextFrame.t - curTime);
      const nearest = distPrev <= distNext ? prevFrame : nextFrame;

      const maxGap = 1.5;
      if (Math.min(distPrev, distNext) > maxGap) {
        return { boxes: [], frameCat: 'normal', frameIsThreat: false };
      }

      // Smooth linear interpolation between prevFrame and nextFrame (by track ID, then nearest same-class fallback)
      if (prevFrame !== nextFrame && nextFrame.t > prevFrame.t && curTime >= prevFrame.t && curTime <= nextFrame.t && (nextFrame.t - prevFrame.t) <= maxGap) {
        const alpha = (curTime - prevFrame.t) / (nextFrame.t - prevFrame.t);
        const nextBoxes = nextFrame.boxes || [];
        const nextById = new Map(nextBoxes.map((b) => [b.id, b]));
        const matchedNextIds = new Set();
        const interpolated = [];

        (prevFrame.boxes || []).forEach((b) => {
          const cx1 = (b.nx1 + b.nx2) * 0.5;
          const cy1 = (b.ny1 + b.ny2) * 0.5;
          const areaA = Math.max(1e-5, (b.nx2 - b.nx1) * (b.ny2 - b.ny1));
          let nb = nextById.get(b.id);
          if (nb) {
            const cxn = (nb.nx1 + nb.nx2) * 0.5;
            const cyn = (nb.ny1 + nb.ny2) * 0.5;
            const areaB = Math.max(1e-5, (nb.nx2 - nb.nx1) * (nb.ny2 - nb.ny1));
            const areaRatio = areaB / areaA;
            if (Math.hypot(cxn - cx1, cyn - cy1) > 0.24 || areaRatio < 0.40 || areaRatio > 2.4) {
              nb = null;
            }
          }
          if (!nb) {
            let bestDist = 0.20;
            for (const cand of nextBoxes) {
              if (matchedNextIds.has(cand.id)) continue;
              if ((cand.class_name || 'person') !== (b.class_name || 'person')) continue;
              const cx2 = (cand.nx1 + cand.nx2) * 0.5;
              const cy2 = (cand.ny1 + cand.ny2) * 0.5;
              const areaC = Math.max(1e-5, (cand.nx2 - cand.nx1) * (cand.ny2 - cand.ny1));
              const ar = areaC / areaA;
              if (ar < 0.42 || ar > 2.3) continue;
              const dist = Math.hypot(cx2 - cx1, cy2 - cy1);
              if (dist < bestDist) {
                bestDist = dist;
                nb = cand;
              }
            }
          }
          if (!nb) {
            if (alpha < 0.5) interpolated.push(b);
            return;
          }
          matchedNextIds.add(nb.id);
          interpolated.push({
            ...b,
            nx1: b.nx1 + (nb.nx1 - b.nx1) * alpha,
            ny1: b.ny1 + (nb.ny1 - b.ny1) * alpha,
            nx2: b.nx2 + (nb.nx2 - b.nx2) * alpha,
            ny2: b.ny2 + (nb.ny2 - b.ny2) * alpha,
            is_incident_actor: b.is_incident_actor || nb.is_incident_actor,
          });
        });

        // Surface newly-entered boxes from nextFrame once past the midpoint so boxes never lag or stay missing
        if (alpha >= 0.5) {
          nextBoxes.forEach((nb) => {
            if (!matchedNextIds.has(nb.id)) {
              interpolated.push(nb);
            }
          });
        }

        return {
          boxes: interpolated,
          frameCat: nearest.category || 'normal',
          frameIsThreat: Boolean(nearest.is_threat),
        };
      }

      return {
        boxes: nearest.boxes || [],
        frameCat: nearest.category || 'normal',
        frameIsThreat: Boolean(nearest.is_threat),
      };
    };

    const drawOverlay = () => {
      const canvas = canvasRef.current;
      const videoEl = videoRef.current;
      if (!canvas) {
        animId = requestAnimationFrame(drawOverlay);
        return;
      }

      const canvasRect = canvas.getBoundingClientRect();
      const stageW = canvasRect.width || (canvas.parentElement ? canvas.parentElement.clientWidth : 640);
      const stageH = canvasRect.height || (canvas.parentElement ? canvas.parentElement.clientHeight : 360);
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.max(1, Math.round(stageW * dpr));
      const targetH = Math.max(1, Math.round(stageH * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, stageW, stageH);

      if (showBBoxes && activeSession && videoEl && videoEl.readyState >= 1 && videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
        // Compute exact object-fit: contain rendered video sub-rectangle relative to the canvas
        const videoRect = videoEl.getBoundingClientRect();
        const boxW = videoRect.width > 0 ? videoRect.width : stageW;
        const boxH = videoRect.height > 0 ? videoRect.height : stageH;
        const baseX = videoRect.width > 0 ? (videoRect.left - canvasRect.left) : 0;
        const baseY = videoRect.height > 0 ? (videoRect.top - canvasRect.top) : 0;
        const vw = videoEl.videoWidth;
        const vh = videoEl.videoHeight;
        const scale = Math.min(boxW / Math.max(1, vw), boxH / Math.max(1, vh));
        const drawW = vw * scale;
        const drawH = vh * scale;
        const offsetX = baseX + (boxW - drawW) / 2;
        const offsetY = baseY + (boxH - drawH) / 2;

        const curTime = videoEl.currentTime || 0;
        const { boxes, frameCat, frameIsThreat } = getBoxesForTime(curTime);

        boxes.forEach((b) => {
          const x1 = offsetX + b.nx1 * drawW;
          const y1 = offsetY + b.ny1 * drawH;
          const bw = Math.max(2, (b.nx2 - b.nx1) * drawW);
          const bh = Math.max(2, (b.ny2 - b.ny1) * drawH);

          const isThreatBox = Boolean(b.is_incident_actor || b.is_threat_obj);
          const strokeColor = isThreatBox ? '#ef4444' : '#38bdf8';
          const fillTint = isThreatBox ? 'rgba(239, 68, 68, 0.16)' : 'rgba(56, 189, 248, 0.08)';

          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = isThreatBox ? 2.5 : 1.5;
          ctx.fillStyle = fillTint;
          ctx.fillRect(x1, y1, bw, bh);
          ctx.strokeRect(x1, y1, bw, bh);

          const confPct = Math.round((b.conf || 0.85) * 100);
          const tag = b.is_threat_obj
            ? `${(b.class_name || 'THREAT').toUpperCase()} ${confPct}%`
            : isThreatBox && frameIsThreat
              ? `#${b.id} ${frameCat.replace('_', ' ').toUpperCase()} ${confPct}%`
              : `#${b.id} ${b.class_name || 'person'} ${confPct}%`;

          ctx.font = 'bold 11px JetBrains Mono, monospace';
          const textW = ctx.measureText(tag).width + 10;
          const badgeY = y1 >= 22 ? y1 - 20 : y1 + 2;
          ctx.fillStyle = isThreatBox ? 'rgba(239, 68, 68, 0.92)' : 'rgba(56, 189, 248, 0.88)';
          ctx.fillRect(x1, badgeY, Math.max(textW, 64), 20);
          ctx.fillStyle = isThreatBox ? '#ffffff' : '#020617';
          ctx.fillText(tag, x1 + 5, badgeY + 14);
        });
      }

      animId = requestAnimationFrame(drawOverlay);
    };

    animId = requestAnimationFrame(drawOverlay);
    return () => cancelAnimationFrame(animId);
  }, [showBBoxes, activeSession, videoTracks, liveTracks, videoMeta, isWebcamActive]);

  // Live Mobile / Webcam Stream -> Sequential WS or HTTP frame inference for zero-lag detections
  useEffect(() => {
    if (!isWebcamActive || !activeSessionId) {
      setLiveCameraStatus(null);
      return;
    }
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
    }

    let cancelled = false;
    let timerId = null;

    const pumpFrame = async () => {
      if (cancelled) return;
      const videoEl = videoRef.current;
      if (videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
        const targetW = Math.min(480, videoEl.videoWidth);
        const targetH = Math.max(1, Math.round((targetW / videoEl.videoWidth) * videoEl.videoHeight));
        const offscreen = captureCanvasRef.current;
        offscreen.width = targetW;
        offscreen.height = targetH;
        offscreen.getContext('2d').drawImage(videoEl, 0, 0, targetW, targetH);
        const jpegData = offscreen.toDataURL('image/jpeg', 0.7);

        const ws = wsRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
          try {
            ws.send(JSON.stringify({ type: 'CLIENT_FRAME', data: jpegData }));
          } catch {
            // Fall through on WS error
          }
        } else {
          try {
            const resp = await fetch(`${API_BASE_URL}/api/camera/frame`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ data: jpegData }),
            });
            if (!cancelled && resp.ok) {
              const pkt = await resp.json();
              applyTelemetryPacket(pkt);
            }
          } catch {
            // Backend offline or waking up
          }
        }
      }
      if (!cancelled) {
        timerId = setTimeout(pumpFrame, 450);
      }
    };

    timerId = setTimeout(pumpFrame, 250);
    return () => {
      cancelled = true;
      if (timerId) clearTimeout(timerId);
    };
  }, [isWebcamActive, activeSessionId]);

  // Shared Upload & Neural Analysis helper (used by File Upload & Camera Snap & Analyze)
  const analyzeSelectedFile = async (file) => {
    if (!file) return;
    stopCameraStream();
    setLiveTracks([]);
    const isImg = file.type.startsWith('image/') || /\.(jpg|jpeg|png|webp|bmp)$/i.test(file.name);
    const probeVideo = document.createElement('video');
    const canPlayMime = !isImg && file.type ? probeVideo.canPlayType(file.type) : '';
    const isBrowserPlayable = Boolean(canPlayMime) || /\.(mp4|webm|ogg|m4v)$/i.test(file.name);
    const localBlobUrl = URL.createObjectURL(file);
    let resolvedMediaType = isImg ? 'image' : 'video';

    const newSess = createNewSession({
      title: file.name,
      source: isImg ? "Uploaded Image" : "Uploaded Video",
      mediaType: resolvedMediaType,
      videoSrc: isImg ? '' : localBlobUrl,
      annotatedImg: isImg ? localBlobUrl : null,
      fallbackBlobUrl: localBlobUrl,
      remoteVideoUrl: '',
      activeVideoId: null,
      events: [],
      messages: [
        {
          sender: "bot",
          text: `Uploading and analyzing ${file.name} with Ocula perception engine...`
        }
      ],
      isWebcamActive: false,
      isUploading: true,
    });
    const targetSessionId = newSess.id;

    const formData = new FormData();
    formData.append("file", file);
    setUploadStage({ active: true, phase: 'uploading', pct: 8, label: `Uploading ${file.name}...` });

    try {
      const uploadResponse = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', `${API_BASE_URL}/api/upload`);
        xhr.upload.onprogress = (ev) => {
          if (ev.lengthComputable && ev.total > 0) {
            const rawPct = Math.round((ev.loaded / ev.total) * 54);
            setUploadStage({
              active: true,
              phase: rawPct >= 52 ? 'analyzing' : 'uploading',
              pct: Math.max(10, Math.min(54, rawPct)),
              label: rawPct >= 52 ? 'Running Neural Threat Engine & H.264 Sync...' : `Uploading ${file.name}...`,
            });
          }
        };
        xhr.upload.onload = () => {
          setUploadStage({
            active: true,
            phase: 'analyzing',
            pct: 58,
            label: 'Running Neural Threat Engine & H.264 Sync...',
          });
        };
        xhr.onload = () => {
          let parsed = null;
          try {
            parsed = xhr.responseText ? JSON.parse(xhr.responseText) : null;
          } catch {
            parsed = null;
          }
          resolve({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, result: parsed });
        };
        xhr.onerror = () => reject(new Error('Network error during upload'));
        xhr.send(formData);
      });

      const { ok, status, result } = uploadResponse;

      if (!ok || !result) {
        const errDetail = result?.detail || result?.message || `HTTP ${status}`;
        setUploadStage({ active: false, phase: 'idle', pct: 0, label: '' });
        updateSession(targetSessionId, (prevSess) => ({
          isUploading: false,
          messages: [
            ...prevSess.messages,
            {
              sender: "bot",
              text: `Backend analysis returned ${errDetail} (${API_BASE_URL}). Local preview remains active below; if Render Free just woke up or ran out of memory on a large video, retry with a shorter clip.`
            }
          ],
        }), { persist: false });
        return;
      }

      setUploadStage({ active: false, phase: 'idle', pct: 100, label: '' });
      console.log("Analysis Result from Backend:", result);

      const patch = { isUploading: false, fallbackBlobUrl: localBlobUrl };
      if (result.media_type) {
        resolvedMediaType = result.media_type;
        patch.mediaType = result.media_type;
      }
      if (result.video_id) {
        patch.activeVideoId = result.video_id;
      }

      if (result.analysis) {
        const ana = result.analysis;
        if (ana.annotated_image_url) {
          patch.annotatedImg = resolveMediaUrl(ana.annotated_image_url);
        }

        if (resolvedMediaType !== 'image' && (result.video_url || result.relative_url)) {
          const remoteUrl = resolveMediaUrl(result.video_url || result.relative_url);
          patch.remoteVideoUrl = remoteUrl;
          const localVideoDecoded = Boolean(
            videoRef.current
            && videoRef.current.readyState >= 1
            && videoRef.current.videoWidth > 0
            && videoRef.current.videoHeight > 0
          );
          // Switch to backend H.264 stream whenever the file was transcoded (e.g. .avi/.mov or mp4v .mp4) or local blob failed to decode
          if (!isBrowserPlayable || Boolean(result.was_transcoded) || !localVideoDecoded) {
            patch.videoSrc = remoteUrl;
          }
        }

        if (Array.isArray(ana.frame_tracks)) {
          patch.videoTracks = ana.frame_tracks;
        }
        if (ana.frame_width && ana.frame_height) {
          patch.videoMeta = { width: ana.frame_width, height: ana.frame_height };
        }

        const newEvt = {
          event_id: `evt_${Date.now()}`,
          category: ana.category,
          t_start: ana.t_start || 0.0,
          t_end: ana.t_end || 0.0,
          confidence: ana.confidence,
          severity: ana.severity,
          summary: ana.summary
        };

        updateSession(targetSessionId, (prevSess) => ({
          ...patch,
          events: [newEvt],
          messages: [
            ...prevSess.messages,
            {
              sender: "bot",
              text: `${ana.label} identified with ${(ana.confidence * 100).toFixed(1)}% confidence.\n\n${ana.summary}`
            }
          ],
        }));

        if (ana.people_count !== undefined) {
          setTelemetry(prev => ({
            ...prev,
            unique_people: ana.people_count,
            active_tracks: ana.detections ? ana.detections.length : prev.active_tracks
          }));
        }
      } else {
        updateSession(targetSessionId, patch, { persist: false });
      }
    } catch (err) {
      console.warn("Backend offline or upload handled locally:", err);
      updateSession(targetSessionId, (prevSess) => ({
        isUploading: false,
        messages: [
          ...prevSess.messages,
          {
            sender: "bot",
            text: `Could not reach analysis backend at ${API_BASE_URL} (${err.message || 'network timeout'}). Local media preview remains active; if your backend is waking from sleep, wait ~30s and retry.`
          }
        ],
      }), { persist: false });
    } finally {
      if (resolvedMediaType !== 'image' && !isBrowserPlayable) {
        setTimeout(() => {
          if (videoRef.current) {
            videoRef.current.load();
            videoRef.current.play().catch(() => {});
          }
        }, 150);
      }
    }
  };

  // Multi-Modal Video & Image Ingestion Handler (creates a dedicated isolated session)
  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    await analyzeSelectedFile(file);
  };

  // Launch from Link
  const handleLinkSubmit = async () => {
    if (!pastedUrl.trim()) return;

    const newSess = createNewSession({
      title: pastedUrl.slice(0, 32) + "...",
      source: "Stream URL",
      mediaType: "video",
      videoSrc: "",
      events: [],
    });
    setShowLinkInput(false);

    try {
      const res = await fetch(`${API_BASE_URL}/api/stream/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source_type: 'url', url_or_path: pastedUrl })
      });
      const data = await res.json();
      if (data.video_id) {
        updateSession(newSess.id, { activeVideoId: data.video_id });
      }
    } catch (err) {
      console.log("URL stream started");
    }
  };

  // Launch or Switch Device Camera (Supports both Front 'user' and Rear 'environment' lenses)
  const handleWebcamLaunch = async (requestedFacing = cameraFacing, options = {}) => {
    const { reuseSession = false } = options;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert("Camera API requires HTTPS or localhost in this browser.");
      return;
    }

    stopCameraStream();

    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: requestedFacing },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
    } catch {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } catch (err) {
        alert("Camera input unavailable: " + err.message);
        return;
      }
    }

    mediaStreamRef.current = stream;
    setCameraFacing(requestedFacing);
    const lensLabel = requestedFacing === 'user' ? 'Front' : 'Rear';

    if (reuseSession && activeSessionId) {
      updateSession(activeSessionId, {
        title: `Device Camera (${lensLabel})`,
        isWebcamActive: true,
      }, { persist: false });
    } else {
      createNewSession({
        title: `Device Camera (${lensLabel})`,
        source: "Camera",
        mediaType: "video",
        videoSrc: "",
        activeVideoId: "live_stream",
        isWebcamActive: true,
        messages: [
          {
            sender: "bot",
            text: `${lensLabel} camera active. Live detections stream when WebSocket is connected, or tap "Snap & Analyze" anytime for an instant neural snapshot.`
          }
        ],
      });
    }

    setTimeout(() => {
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play().catch(() => {});
      }
    }, 60);
  };

  const handleToggleCameraFacing = () => {
    const nextFacing = cameraFacing === 'environment' ? 'user' : 'environment';
    handleWebcamLaunch(nextFacing, { reuseSession: true });
  };

  const handleCaptureCameraFrame = () => {
    const videoEl = videoRef.current;
    if (!videoEl || !videoEl.videoWidth || !videoEl.videoHeight) return;
    const snapCanvas = document.createElement('canvas');
    snapCanvas.width = videoEl.videoWidth;
    snapCanvas.height = videoEl.videoHeight;
    snapCanvas.getContext('2d').drawImage(videoEl, 0, 0, snapCanvas.width, snapCanvas.height);
    snapCanvas.toBlob((blob) => {
      if (!blob) return;
      const snapFile = new File([blob], `camera_${cameraFacing}_${Date.now()}.jpg`, { type: 'image/jpeg' });
      analyzeSelectedFile(snapFile);
    }, 'image/jpeg', 0.9);
  };

  // Conversational Query Execution (scoped strictly to the active session)
  const handleExecuteQuery = async (queryText, targetSessionOverride = null, targetVideoOverride = null) => {
    if (!queryText.trim()) return;

    const targetSessionId = targetSessionOverride || activeSessionId;
    const targetVideoId = targetVideoOverride ?? activeVideoId;

    if (targetSessionId) {
      updateSession(targetSessionId, (prevSess) => ({
        messages: [...prevSess.messages, { sender: 'user', text: queryText }]
      }));
    }
    setChatInput('');
    setIsQuerying(true);

    try {
      const res = await fetch(`${API_BASE_URL}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: queryText, video_id: targetVideoId })
      });
      const data = await res.json();

      if (targetSessionId) {
        updateSession(targetSessionId, (prevSess) => ({
          messages: [
            ...prevSess.messages,
            {
              sender: 'bot',
              text: (data.answer || '').replace(/\*\*/g, ''),
              media_url: data.media_url,
              keyframe_url: data.keyframe_url
            }
          ]
        }));
      }
    } catch (err) {
      setTimeout(() => {
        if (targetSessionId) {
          updateSession(targetSessionId, (prevSess) => ({
            messages: [
              ...prevSess.messages,
              { sender: 'bot', text: `Could not reach the Ocula backend for query: "${queryText}". Verify the API server is running on port 8000.` }
            ]
          }));
        }
      }, 200);
    } finally {
      setIsQuerying(false);
    }
  };

  return (
    <>
      {/* Google Stitch Continuous Living Aurora & Micro-Vector Dot Canvas */}
      <StitchDotCanvas />

      {/* 3. Three-Lines Slide-Out Drawer Navigation */}
      <div 
        className={`stitch-drawer-overlay ${isDrawerOpen ? 'open' : ''}`}
        onClick={() => setIsDrawerOpen(false)}
      />

      <aside className={`stitch-drawer-sidebar ${isDrawerOpen ? 'open' : ''}`}>
        <div className="drawer-header">
          <div className="stitch-brand-logo" onClick={startNewAnalysis}>
            <img src="/ocula_crest_lum.png" alt="Ocula" className="stitch-logo-img" />
            <span>Ocula</span>
          </div>
          <button 
            className="drawer-close-btn" 
            onClick={() => setIsDrawerOpen(false)}
            title="Close Drawer"
          >
            <X size={18} />
          </button>
        </div>

        <button
          className="new-chat-pill"
          onClick={startNewAnalysis}
          title="Start New Analysis"
        >
          <Plus size={16} color="#38bdf8" />
          <span>New Analysis</span>
        </button>

        <div className="drawer-section drawer-history-section">
          <div className="drawer-section-title">
            Surveillance Analyses ({sessionList.length})
          </div>
          <div className="drawer-history-list">
            {sessionList.length === 0 ? (
              <div className="drawer-empty-note">No saved analyses yet.</div>
            ) : (
              sessionList.map((sess) => (
                <div key={sess.id} className="rail-session-row">
                  <button
                    className={`rail-session-item ${activeSessionId === sess.id ? 'active' : ''}`}
                    onClick={() => selectSession(sess.id)}
                    title={`${sess.title} (${sess.source})`}
                  >
                    {sess.mediaType === 'image' ? <Eye size={14} color="#38bdf8" /> : <Video size={14} color="#38bdf8" />}
                    <span className="rail-session-title">{sess.title}</span>
                    {activeSessionId === sess.id && <span className="live-indicator-dot" />}
                  </button>
                  <button
                    className="rail-session-delete"
                    onClick={(e) => deleteSession(e, sess.id)}
                    title="Remove analysis"
                    aria-label={`Remove ${sess.title}`}
                  >
                    <X size={13} />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="drawer-intel-block">
          <button
            type="button"
            className={`drawer-accordion-btn ${showSystemIntel ? 'open' : ''}`}
            onClick={() => setShowSystemIntel(!showSystemIntel)}
          >
            <span>System intelligence</span>
            <ChevronDown
              size={13}
              style={{
                transform: showSystemIntel ? 'rotate(180deg)' : 'rotate(0deg)',
                transition: 'transform 0.16s ease'
              }}
            />
          </button>

          {showSystemIntel && (
            <div className="drawer-telemetry-box">
              <div className="drawer-telemetry-row">
                <span>Model</span>
                <span className="drawer-telemetry-val">{telemetry.modelEngine}</span>
              </div>
              <div className="drawer-telemetry-row">
                <span>Runtime</span>
                <span className="drawer-telemetry-val">{telemetry.device}</span>
              </div>
              <div className="drawer-telemetry-row">
                <span>Throughput</span>
                <span className="drawer-telemetry-val">{telemetry.fps.toFixed(1)} FPS · {telemetry.latency_ms.toFixed(0)} ms</span>
              </div>
            </div>
          )}
        </div>

        <div className="rail-footer">
          <button
            type="button"
            className="rail-footer-link"
            onClick={() => { setAccountView('privacy'); setIsDrawerOpen(false); }}
          >
            Privacy
          </button>
          <button
            type="button"
            className="rail-footer-link"
            onClick={() => { setAccountView('terms'); setIsDrawerOpen(false); }}
          >
            Terms
          </button>
        </div>
      </aside>

      {/* 4. Main Application Shell */}
      <div className="app-shell-aurora">
        {/* Top Header with Three-Lines Menu */}
        <header className="stitch-top-header">
          <div className="stitch-header-left">
            <button 
              className="stitch-hamburger-btn" 
              onClick={() => setIsDrawerOpen(true)}
              title="Open Navigation Menu"
            >
              <Menu size={20} />
            </button>
            <div 
              className="stitch-brand-logo" 
              onClick={startNewAnalysis}
            >
              <img src="/ocula_crest_lum.png" alt="Ocula" className="stitch-logo-img" />
              <span>Ocula</span>
            </div>
          </div>

          <div className="stitch-header-right">
            {currentUser ? (
              <div className="profile-menu-anchor" ref={profileMenuRef}>
                <button
                  type="button"
                  className={`header-profile-pill ${isProfileMenuOpen ? 'open' : ''}`}
                  onClick={() => setIsProfileMenuOpen((v) => !v)}
                  aria-expanded={isProfileMenuOpen}
                  title={currentUser.email}
                >
                  <span className="profile-avatar-circle">
                    {getInitials(currentUser.name)}
                  </span>
                  <span>{currentUser.name}</span>
                  <ChevronDown
                    size={13}
                    color="#71717a"
                    style={{
                      transform: isProfileMenuOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                      transition: 'transform 0.16s ease'
                    }}
                  />
                </button>

                {isProfileMenuOpen && (
                  <div className="profile-popover-menu" role="menu">
                    <div className="profile-popover-header">
                      <span className="profile-popover-avatar">
                        {getInitials(currentUser.name)}
                      </span>
                      <div className="profile-popover-identity">
                        <span className="profile-popover-name">{currentUser.name}</span>
                        <span className="profile-popover-email">{currentUser.email}</span>
                      </div>
                    </div>

                    <div className="profile-popover-divider" />

                    <div className="profile-popover-section">
                      <button
                        type="button"
                        className="profile-popover-item"
                        onClick={() => {
                          setIsProfileMenuOpen(false);
                          setAccountView('profile');
                        }}
                      >
                        <span className="profile-popover-left">
                          <User size={14} color="#71717a" />
                          <span>Account</span>
                        </span>
                      </button>

                      <button
                        type="button"
                        className="profile-popover-item"
                        onClick={() => {
                          setIsProfileMenuOpen(false);
                          setIsDrawerOpen(true);
                        }}
                      >
                        <span className="profile-popover-left">
                          <Clock size={14} color="#71717a" />
                          <span>Saved analyses</span>
                        </span>
                        <span className="profile-popover-count">{sessionList.length}</span>
                      </button>

                      <button
                        type="button"
                        className="profile-popover-item"
                        onClick={() => {
                          setIsProfileMenuOpen(false);
                          startNewAnalysis();
                        }}
                      >
                        <span className="profile-popover-left">
                          <Plus size={14} color="#71717a" />
                          <span>New analysis</span>
                        </span>
                      </button>
                    </div>

                    <div className="profile-popover-divider" />

                    <div className="profile-popover-section">
                      <button
                        type="button"
                        className="profile-popover-item danger"
                        onClick={handleLogout}
                      >
                        <span className="profile-popover-left">
                          <LogOut size={14} />
                          <span>Sign out</span>
                        </span>
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <button
                type="button"
                className="header-profile-pill guest-pill"
                onClick={() => {
                  setAuthError('');
                  setAuthMode('login');
                  setAccountView((v) => (v === 'auth' ? null : 'auth'));
                }}
              >
                <span className="profile-avatar-circle guest">
                  <User size={13} />
                </span>
                <span>Sign in</span>
              </button>
            )}
          </div>
        </header>

        {/* Main Stage */}
        <main className="aurora-main-stage">
          {/* =============================================================== */}
          {/* ACCOUNT VIEW: EDITORIAL MINIMAL SIGN IN / PROFILE PAGE          */}
          {/* =============================================================== */}
          {accountView === 'auth' ? (
            <div className="auth-page-shell">
              <div className="auth-column">
                <button
                  type="button"
                  className="auth-back-link"
                  onClick={() => setAccountView(null)}
                >
                  <ArrowLeft size={14} /> Back
                </button>

                <h1 className="auth-page-title">
                  {authMode === 'login' ? 'Sign in to Ocula' : 'Create your account'}
                </h1>
                <p className="auth-page-subtitle">
                  {authMode === 'login'
                    ? 'Restore your previous surveillance feeds and conversations.'
                    : 'Save your analyses, detections, and chat history to your account.'}
                </p>

                <form className="auth-form" onSubmit={handleAuthSubmit}>
                  {authMode === 'register' && (
                    <div className="auth-field-group">
                      <label className="auth-field-label">Name</label>
                      <input
                        type="text"
                        className="auth-input"
                        placeholder="Alex"
                        value={authForm.name}
                        onChange={(e) => setAuthForm((f) => ({ ...f, name: e.target.value }))}
                        required
                        autoFocus
                      />
                    </div>
                  )}

                  <div className="auth-field-group">
                    <label className="auth-field-label">Email</label>
                    <input
                      type="email"
                      className="auth-input"
                      placeholder="name@example.com"
                      value={authForm.email}
                      onChange={(e) => setAuthForm((f) => ({ ...f, email: e.target.value }))}
                      required
                      autoFocus={authMode === 'login'}
                    />
                  </div>

                  <div className="auth-field-group">
                    <label className="auth-field-label">Password</label>
                    <div className="auth-input-wrap">
                      <input
                        type={showAuthPassword ? 'text' : 'password'}
                        className="auth-input with-toggle"
                        placeholder="Enter password"
                        value={authForm.password}
                        onChange={(e) => setAuthForm((f) => ({ ...f, password: e.target.value }))}
                        required
                      />
                      <button
                        type="button"
                        className="auth-pw-toggle"
                        onClick={() => setShowAuthPassword((v) => !v)}
                        aria-label={showAuthPassword ? 'Hide password' : 'Show password'}
                      >
                        {showAuthPassword ? <EyeOff size={15} /> : <Eye size={15} />}
                      </button>
                    </div>
                  </div>

                  {authError && <div className="auth-error-banner">{authError}</div>}

                  <button
                    type="submit"
                    className="auth-submit-btn"
                    disabled={isAuthBusy}
                  >
                    {isAuthBusy
                      ? 'Please wait...'
                      : authMode === 'login'
                        ? 'Continue'
                        : 'Create account'}
                  </button>
                </form>

                <div className="auth-switch-line">
                  {authMode === 'login' ? (
                    <>
                      Don&apos;t have an account?
                      <button
                        type="button"
                        className="auth-switch-btn"
                        onClick={() => { setAuthMode('register'); setAuthError(''); }}
                      >
                        Create one
                      </button>
                    </>
                  ) : (
                    <>
                      Already have an account?
                      <button
                        type="button"
                        className="auth-switch-btn"
                        onClick={() => { setAuthMode('login'); setAuthError(''); }}
                      >
                        Sign in
                      </button>
                    </>
                  )}
                </div>
              </div>
            </div>
          ) : accountView === 'profile' && currentUser ? (
            <div className="auth-page-shell">
              <div className="auth-column">
                <button
                  type="button"
                  className="auth-back-link"
                  onClick={() => setAccountView(null)}
                >
                  <ArrowLeft size={14} /> Back
                </button>

                <div className="profile-identity-row">
                  <span className="profile-avatar-clean">
                    {getInitials(currentUser.name)}
                  </span>
                  <div>
                    <div className="auth-page-title" style={{ fontSize: '1.35rem' }}>{currentUser.name}</div>
                    <div style={{ fontSize: '0.86rem', color: '#71717a', marginTop: '2px' }}>{currentUser.email}</div>
                  </div>
                </div>

                <div className="profile-meta-list">
                  <div className="profile-meta-row">
                    <span>Saved analyses</span>
                    <span className="profile-meta-val">{sessionList.length}</span>
                  </div>
                  <div className="profile-meta-row">
                    <span>Persistence</span>
                    <span className="profile-meta-val">Synced to account</span>
                  </div>
                </div>

                <div className="profile-actions-stack">
                  <button
                    type="button"
                    className="auth-submit-btn"
                    style={{ marginTop: 0 }}
                    onClick={() => { setAccountView(null); setIsDrawerOpen(true); }}
                  >
                    View saved analyses
                  </button>
                  <button
                    type="button"
                    className="auth-secondary-btn"
                    onClick={handleLogout}
                  >
                    <LogOut size={14} /> Sign out
                  </button>
                </div>
              </div>
            </div>
          ) : accountView === 'privacy' ? (
            <div className="legal-page-shell">
              <article className="legal-article">
                <button
                  type="button"
                  className="auth-back-link"
                  onClick={() => setAccountView(null)}
                >
                  <ArrowLeft size={14} /> Back
                </button>

                <h1 className="legal-doc-title">Privacy Policy</h1>
                <p className="legal-doc-meta">Local Edge Architecture · Updated 2026</p>

                <div className="legal-doc-divider" />

                <section className="legal-section">
                  <h2 className="legal-section-heading">On-device video processing</h2>
                  <p className="legal-section-body">
                    Video frames, object tracks, and conversational queries are processed locally on your configured host hardware. No raw footage or keyframe imagery is sent to external cloud providers or third-party inference APIs.
                  </p>
                </section>

                <section className="legal-section">
                  <h2 className="legal-section-heading">Local storage and account history</h2>
                  <p className="legal-section-body">
                    Event metadata, bounding-box tracks, and vector embeddings live in local SQLite, Parquet, and LanceDB files under your workspace directory. If you browse without signing in, session history clears when you close the app; signed-in accounts keep their saved sessions in local SQLite storage until you delete them.
                  </p>
                </section>

                <section className="legal-section">
                  <h2 className="legal-section-heading">Grounded query access</h2>
                  <p className="legal-section-body">
                    Chat responses read directly from your local session records, verified tracking tables, and sampled video frames without transmitting history outside your machine.
                  </p>
                </section>
              </article>
            </div>
          ) : accountView === 'terms' ? (
            <div className="legal-page-shell">
              <article className="legal-article">
                <button
                  type="button"
                  className="auth-back-link"
                  onClick={() => setAccountView(null)}
                >
                  <ArrowLeft size={14} /> Back
                </button>

                <h1 className="legal-doc-title">Terms of Service</h1>
                <p className="legal-doc-meta">Authorized Operator Guidelines · 2026</p>

                <div className="legal-doc-divider" />

                <section className="legal-section">
                  <h2 className="legal-section-heading">Authorized surveillance use</h2>
                  <p className="legal-section-body">
                    Ocula is designed for authorized security operators, safety reviewers, and forensic video analysis. You are responsible for ensuring proper monitoring notices and compliance with applicable local privacy and recording laws.
                  </p>
                </section>

                <section className="legal-section">
                  <h2 className="legal-section-heading">Probabilistic detections</h2>
                  <p className="legal-section-body">
                    Activity classifications, bounding boxes, and confidence scores are automated model outputs intended to assist human review rather than replace operator judgment or emergency response protocols.
                  </p>
                </section>

                <section className="legal-section">
                  <h2 className="legal-section-heading">Local credentials and data responsibility</h2>
                  <p className="legal-section-body">
                    Account passwords are salted and hashed locally on your host. Operators maintain full custody over uploaded footage, exported clips, and stored analysis logs.
                  </p>
                </section>
              </article>
            </div>
          ) : !activeSession ? (
            <div className="stitch-home-container">
              <div className="stitch-greeting-hero">
                <h1 className="stitch-headline-gradient">
                  Hello, {currentUser ? currentUser.name : 'Operator'}
                </h1>
                <p className="stitch-subheadline">
                  How can Ocula assist with your video intelligence today?
                </p>
              </div>

              {/* Floating Liquid Glassmorphism Prompt Island */}
              <div className="stitch-prompt-island">
                <textarea
                  className="stitch-prompt-textarea"
                  placeholder="Upload surveillance footage, enter a stream link, or describe what to detect..."
                  value={homePrompt}
                  onChange={(e) => setHomePrompt(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      if (homePrompt.trim()) {
                        const promptStr = homePrompt.trim();
                        const newSess = createNewSession({
                          title: promptStr.slice(0, 28) + "...",
                          source: "Conversational",
                          mediaType: "video",
                          videoSrc: "/demo_surveillance.mp4",
                          activeVideoId: "demo_surveillance",
                          events: DEFAULT_PRIMARY_SESSION.events,
                        });
                        setHomePrompt('');
                        handleExecuteQuery(promptStr, newSess.id, "demo_surveillance");
                      }
                    }
                  }}
                />

                {showLinkInput && (
                  <div className="link-ingest-bar">
                    <input
                      type="text"
                      className="pill-text-input"
                      placeholder="Paste YouTube or public Google Drive link..."
                      value={pastedUrl}
                      onChange={(e) => setPastedUrl(e.target.value)}
                    />
                    <button className="fluid-pill-btn" onClick={handleLinkSubmit} style={{ background: '#38bdf8', color: '#000000' }}>
                      Ingest Link
                    </button>
                    <button className="fluid-pill-btn" onClick={() => setShowLinkInput(false)}>
                      <X size={14} />
                    </button>
                  </div>
                )}

                <div className="stitch-prompt-toolbar">
                  <div className="prompt-icon-group">
                    {/* Hidden Native File Input */}
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="video/*,image/*"
                      style={{ display: 'none' }}
                      onChange={handleFileUpload}
                    />
                    <button
                      className="fluid-pill-btn"
                      onClick={() => fileInputRef.current?.click()}
                    >
                      <Upload size={14} color="#38bdf8" />
                      <span>{isUploading ? "Analyzing..." : "Upload Video / Image"}</span>
                    </button>

                    <button
                      className="fluid-pill-btn"
                      onClick={() => setShowLinkInput(!showLinkInput)}
                    >
                      <LinkIcon size={14} color="#818cf8" />
                      <span>Stream Link</span>
                    </button>

                    <button className="fluid-pill-btn" onClick={() => handleWebcamLaunch('environment')}>
                      <Camera size={14} color="#38bdf8" />
                      <span>Rear Cam</span>
                    </button>

                    <button className="fluid-pill-btn" onClick={() => handleWebcamLaunch('user')}>
                      <RefreshCw size={14} color="#10b981" />
                      <span>Front Cam</span>
                    </button>
                  </div>

                  <button
                    className="stitch-send-btn"
                    onClick={() => {
                      const promptStr = homePrompt.trim();
                      const newSess = createNewSession({
                        title: promptStr ? promptStr.slice(0, 28) + "..." : "Active Video Stream",
                        source: "Direct Launch",
                        mediaType: "video",
                        videoSrc: "/demo_surveillance.mp4",
                        activeVideoId: "demo_surveillance",
                        events: DEFAULT_PRIMARY_SESSION.events,
                      });
                      setHomePrompt('');
                      if (promptStr) handleExecuteQuery(promptStr, newSess.id, "demo_surveillance");
                    }}
                    title="Execute Intelligence Query"
                  >
                    <Send size={18} />
                  </button>
                </div>
              </div>

              {/* Google Stitch Suggestion Grid */}
              <div className="stitch-suggestion-grid">
                <button
                  className="stitch-suggestion-card"
                  onClick={() => {
                    setHomePrompt("Monitor perimeter for loitering and restricted entry breaches");
                  }}
                >
                  <div className="suggestion-icon-circle">
                    <Compass size={18} />
                  </div>
                  <div className="suggestion-card-title">Perimeter Security Audit</div>
                  <div className="suggestion-card-desc">
                    Evaluate dwell time inside restricted boundaries with tripwire alerts.
                  </div>
                </button>

                <button
                  className="stitch-suggestion-card"
                  onClick={() => {
                    setHomePrompt("Detect physical altercations, falls, and crowd congestion");
                  }}
                >
                  <div className="suggestion-icon-circle">
                    <AlertTriangle size={18} />
                  </div>
                  <div className="suggestion-card-title">Incident & Fall Detection</div>
                  <div className="suggestion-card-desc">
                    Track horizontal posture aspect ratios and sudden keypoint kinetic spikes.
                  </div>
                </button>

                <button
                  className="stitch-suggestion-card"
                  onClick={() => {
                    setHomePrompt("Generate full chronological summary with people count and heatmap");
                  }}
                >
                  <div className="suggestion-icon-circle">
                    <Clock size={18} />
                  </div>
                  <div className="suggestion-card-title">Chronological Intelligence</div>
                  <div className="suggestion-card-desc">
                    Extract timestamped event summaries and render zero re-inference TURBO heatmaps.
                  </div>
                </button>
              </div>
            </div>
          ) : (
            /* ============================================================= */
            /* VIEW 2: ACTIVE WORKSTATION (VIDEO + CONVERSATION)             */
            /* ============================================================= */
            <div className="aurora-workstation-layout">
              {/* Left Column: Floating Video Player & Telemetry */}
              <div className="workstation-visual-stage">
                <div className="floating-aurora-video-card">
                  <div className="ambient-aurora-glow"></div>
                  
                  <div ref={videoStageRef} className={`video-render-stage ${isUploading ? 'uploading' : ''}`} style={{
                    filter: claheGrade ? 'contrast(1.35) brightness(1.1) saturate(1.2)' : 'none'
                  }}>
                    <button
                      type="button"
                      className="stage-fullscreen-btn"
                      onClick={toggleStageFullscreen}
                      aria-label={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
                      title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen with Boxes'}
                    >
                      {isFullscreen ? <Minimize2 size={15} color="#38bdf8" /> : <Maximize2 size={15} color="#38bdf8" />}
                      <span>{isFullscreen ? 'Exit' : 'Fullscreen'}</span>
                    </button>
                    {isWebcamActive && liveCameraStatus && (
                      <div className={`stage-live-badge ${liveCameraStatus.is_threat ? 'threat' : ''}`}>
                        <span>LIVE AI: {liveCameraStatus.label || liveCameraStatus.category} ({Math.round((liveCameraStatus.confidence || 0.85) * 100)}%)</span>
                      </div>
                    )}
                    {(isUploading || (mediaType === 'video' && !isWebcamActive && isVideoBuffering)) && (() => {
                      const pct = Math.min(99, Math.max(8, Math.round(
                        isUploading ? (uploadStage.active ? uploadStage.pct : 45) : videoBufferPct
                      )));
                      const headline = isUploading
                        ? (uploadStage.label || 'Neural Threat Engine Analyzing Stream...')
                        : 'Loading Surveillance Stream...';
                      const subtext = isUploading
                        ? (uploadStage.phase === 'analyzing'
                          ? 'Detecting entities, timeline threats & web-synced H.264 video'
                          : 'Transferring media to Ocula inference pipeline')
                        : 'Buffering HD video & synchronizing bounding-box tracks';
                      return (
                        <div className="video-stage-loading-hud" role="status" aria-live="polite">
                          <div className="video-loading-card">
                            <div className="video-loading-top">
                              <div className="aurora-pulse-spinner"></div>
                              <div className="video-loading-meta">
                                <span className="video-loading-title">{headline}</span>
                                <span className="video-loading-sub">{subtext}</span>
                              </div>
                              <span className="video-loading-pct">{pct}%</span>
                            </div>
                            <div className="video-loading-bar-track">
                              <div className="video-loading-bar-fill" style={{ width: `${pct}%` }}>
                                <div className="video-loading-bar-shimmer"></div>
                              </div>
                            </div>
                          </div>
                        </div>
                      );
                    })()}
                    {mediaType === 'image' ? (
                      <img
                        src={resolveMediaUrl(annotatedImg || videoSrc || activeSession?.fallbackBlobUrl)}
                        alt="Uploaded Surveillance Frame"
                        className="html5-video-player"
                        style={{ objectFit: 'contain', width: '100%', height: '100%' }}
                        onError={(e) => {
                          const fb = activeSession?.fallbackBlobUrl;
                          if (fb && e.currentTarget.src !== fb) {
                            e.currentTarget.src = fb;
                          }
                        }}
                      />
                    ) : (
                      <>
                        <video
                          ref={videoRef}
                          key={activeSessionId || 'home'}
                          src={isWebcamActive ? undefined : resolveMediaUrl(videoSrc || activeSession?.remoteVideoUrl || activeSession?.fallbackBlobUrl)}
                          poster={annotatedImg ? resolveMediaUrl(annotatedImg) : undefined}
                          controls={!isWebcamActive}
                          autoPlay
                          loop={!isWebcamActive}
                          muted
                          playsInline
                          preload="auto"
                          className="html5-video-player"
                          onLoadStart={() => {
                            if (isWebcamActive) return;
                            setIsVideoBuffering(true);
                            setVideoBufferPct((p) => (p > 12 && p < 95 ? p : 14));
                          }}
                          onLoadedMetadata={() => {
                            if (isWebcamActive) return;
                            setVideoBufferPct((p) => Math.max(p, 35));
                          }}
                          onProgress={(e) => {
                            if (isWebcamActive) return;
                            const v = e.currentTarget;
                            if (v.duration > 0 && v.buffered.length > 0) {
                              const end = v.buffered.end(v.buffered.length - 1);
                              const bufPct = Math.round((end / v.duration) * 100);
                              setVideoBufferPct((p) => Math.max(p, Math.min(96, bufPct)));
                            }
                          }}
                          onWaiting={() => {
                            if (isWebcamActive) return;
                            if (waitingTimerRef.current) clearTimeout(waitingTimerRef.current);
                            waitingTimerRef.current = setTimeout(() => {
                              const v = videoRef.current;
                              if (v && v.readyState < 3) {
                                setIsVideoBuffering(true);
                              }
                            }, 200);
                          }}
                          onLoadedData={() => {
                            if (waitingTimerRef.current) clearTimeout(waitingTimerRef.current);
                            setIsVideoBuffering(false);
                            setVideoBufferPct(100);
                          }}
                          onCanPlay={() => {
                            if (waitingTimerRef.current) clearTimeout(waitingTimerRef.current);
                            setIsVideoBuffering(false);
                            setVideoBufferPct(100);
                          }}
                          onPlaying={() => {
                            if (waitingTimerRef.current) clearTimeout(waitingTimerRef.current);
                            setIsVideoBuffering(false);
                            setVideoBufferPct(100);
                          }}
                          onError={(e) => {
                            const rawFb = activeSession?.remoteVideoUrl || activeSession?.fallbackBlobUrl;
                            const fb = resolveMediaUrl(rawFb);
                            if (!isWebcamActive && fb && e.currentTarget.src !== fb && !e.currentTarget.dataset.fbTried) {
                              e.currentTarget.dataset.fbTried = '1';
                              e.currentTarget.src = fb;
                              e.currentTarget.load();
                              e.currentTarget.play().catch(() => {});
                            } else {
                              if (waitingTimerRef.current) clearTimeout(waitingTimerRef.current);
                              setIsVideoBuffering(false);
                            }
                          }}
                        />
                        <canvas
                          ref={canvasRef}
                          width={640}
                          height={360}
                          className="interactive-overlay-canvas"
                        />
                      </>
                    )}
                  </div>

                  {/* Workstation Controls Island */}
                  <div className="workstation-controls-island">
                    {isWebcamActive && (
                      <>
                        <button
                          className="pill-action-btn active"
                          onClick={handleToggleCameraFacing}
                        >
                          <RefreshCw size={14} /> {cameraFacing === 'environment' ? 'Switch to Front' : 'Switch to Rear'}
                        </button>
                        <button
                          className="pill-action-btn"
                          onClick={handleCaptureCameraFrame}
                        >
                          <Camera size={14} color="#10b981" /> Snap &amp; Analyze
                        </button>
                        <button
                          className="pill-action-btn"
                          onClick={() => {
                            stopCameraStream();
                            if (activeSessionId) {
                              updateSession(activeSessionId, { isWebcamActive: false }, { persist: false });
                            }
                          }}
                        >
                          <X size={14} color="#f87171" /> Stop Camera
                        </button>
                      </>
                    )}

                    <button
                      className={`pill-action-btn ${showBBoxes ? 'active' : ''}`}
                      onClick={() => setShowBBoxes(!showBBoxes)}
                    >
                      {showBBoxes ? <Eye size={14} /> : <EyeOff size={14} />} Bounding Boxes
                    </button>

                    <button
                      className={`pill-action-btn ${claheGrade ? 'active' : ''}`}
                      onClick={() => setClaheGrade(!claheGrade)}
                    >
                      <Sparkles size={14} /> Low-Light CLAHE
                    </button>

                    <button
                      className="pill-action-btn"
                      onClick={() => handleExecuteQuery("Give me a heatmap video of the suspicious activity")}
                    >
                      <Flame size={14} color="#f87171" /> Generate Heatmap
                    </button>

                    <button
                      className="pill-action-btn"
                      onClick={() => setModalType('zoom')}
                    >
                      <ZoomIn size={14} color="#38bdf8" /> Zoom Inspector
                    </button>

                    <button
                      className={`pill-action-btn ${isFullscreen ? 'active' : ''}`}
                      onClick={toggleStageFullscreen}
                      title={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen with Detections'}
                    >
                      {isFullscreen ? <Minimize2 size={14} color="#38bdf8" /> : <Maximize2 size={14} color="#38bdf8" />}
                      {isFullscreen ? ' Exit Fullscreen' : ' Fullscreen'}
                    </button>
                  </div>
                </div>

                {/* Telemetry Bento */}
                <div className="aurora-telemetry-row">
                  <div className="telemetry-glass-tile">
                    <span className="tile-label">Framerate</span>
                    <span className="tile-value">{telemetry.fps.toFixed(1)} <span style={{ fontSize: '0.8rem', color: '#64748b' }}>FPS</span></span>
                  </div>
                  <div className="telemetry-glass-tile">
                    <span className="tile-label">Latency</span>
                    <span className="tile-value">{telemetry.latency_ms.toFixed(1)} <span style={{ fontSize: '0.8rem', color: '#64748b' }}>ms</span></span>
                  </div>
                  <div className="telemetry-glass-tile">
                    <span className="tile-label">Active Tracks</span>
                    <span className="tile-value">{telemetry.active_tracks}</span>
                  </div>
                  <div className="telemetry-glass-tile">
                    <span className="tile-label">Frame Drops</span>
                    <span className="tile-value" style={{ color: telemetry.dropped_frames > 0 ? '#f87171' : '#34d399' }}>
                      {telemetry.dropped_frames}
                    </span>
                  </div>
                </div>

                {/* Incident Timeline Scrubber */}
                <div className="timeline-glass-card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: '700', fontSize: '0.9rem' }}>
                      <Clock size={16} color="#38bdf8" /> Incident Chronology
                    </div>
                    <span className="badge-pill med">{events.length} Events Logged</span>
                  </div>

                  <div className="timeline-pill-row">
                    {events.map((evt) => {
                      const timeCode = `${Math.floor(evt.t_start / 60).toString().padStart(2, '0')}:${Math.floor(evt.t_start % 60).toString().padStart(2, '0')}`;
                      const pillStyle = evt.severity === 'high' ? 'high' : evt.severity === 'medium' ? 'med' : 'low';
                      return (
                        <div
                          key={evt.event_id}
                          className="incident-pill-capsule"
                          onClick={() => {
                            if (videoRef.current) videoRef.current.currentTime = evt.t_start;
                            setModalType('zoom');
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                            <span className={`badge-pill ${pillStyle}`}>{evt.category.replace('_', ' ')}</span>
                            <span style={{ fontSize: '0.74rem', fontFamily: 'JetBrains Mono', color: '#94a3b8' }}>{timeCode}</span>
                          </div>
                          <div style={{ fontSize: '0.82rem', color: '#cbd5e1', lineClamp: 2, display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                            {evt.summary}
                          </div>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: '#64748b' }}>
                            <span>Confidence: {(evt.confidence * 100).toFixed(0)}%</span>
                            <span style={{ color: '#38bdf8', display: 'flex', alignItems: 'center', gap: '2px' }}>
                              Inspect <ArrowUpRight size={10} />
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Right Column: Conversational RAG Stream */}
              <div className="aurora-chat-panel">
                <div className="chat-panel-head">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: '700', fontSize: '0.95rem' }}>
                    <Sparkles size={16} color="#38bdf8" /> Conversational Agent
                  </div>
                  <span className="badge-pill low">Grounded RAG</span>
                </div>

                <div className="chat-scroll-stream">
                  {messages.map((m, idx) => (
                    <div key={idx} className="chat-msg-row">
                      <div className={`chat-msg-bubble ${m.sender}`}>
                        <div style={{ whiteSpace: 'pre-line' }}>{m.text}</div>
                        {m.media_url && (
                          <div style={{ marginTop: '12px', borderRadius: '14px', overflow: 'hidden', border: '1px solid rgba(56, 189, 248, 0.4)' }}>
                            <video src={resolveMediaUrl(m.media_url)} controls autoPlay loop muted style={{ width: '100%', display: 'block' }} />
                          </div>
                        )}
                        {m.keyframe_url && (
                          <div style={{ marginTop: '12px', borderRadius: '14px', overflow: 'hidden', border: '1px solid rgba(56, 189, 248, 0.4)' }}>
                            <img src={resolveMediaUrl(m.keyframe_url)} alt="Keyframe" style={{ width: '100%', display: 'block' }} />
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                  {isQuerying && (
                    <div className="chat-msg-bubble bot" style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#38bdf8' }}>
                      <Activity size={14} />
                      <span style={{ fontSize: '0.85rem' }}>Analyzing video telemetry &amp; frames...</span>
                    </div>
                  )}
                  <div ref={chatEndRef} />
                </div>

                <div className="chat-input-island">
                  <input
                    type="text"
                    className="pill-text-input"
                    placeholder="Ask about timestamps, counts, or request heatmaps..."
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && handleExecuteQuery(chatInput)}
                  />
                  <button
                    className="stitch-send-btn"
                    onClick={() => handleExecuteQuery(chatInput)}
                    style={{ width: '42px', height: '42px' }}
                    title="Send Query"
                  >
                    <Send size={15} />
                  </button>
                </div>
              </div>
            </div>
          )}
        </main>

        {/* ================================================================= */}
        {/* COMPLIANCE & INSPECTION MODALS                                    */}
        {/* ================================================================= */}
        {modalType === 'zoom' && (
          <div className="aurora-modal-backdrop" onClick={() => setModalType(null)}>
            <div
              className="aurora-modal-card"
              onClick={(e) => e.stopPropagation()}
            >
              <div style={{ padding: '20px 24px', borderBottom: '1px solid var(--glass-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: '800', fontSize: '1.1rem' }}>
                  <ZoomIn size={18} color="#38bdf8" /> Kalman-Smoothed Zoom Inspector
                </div>
                <button className="fluid-pill-btn" onClick={() => setModalType(null)} style={{ padding: '6px 10px' }}>
                  <X size={14} />
                </button>
              </div>

              <div style={{ padding: '24px', overflowY: 'auto', fontSize: '0.9rem', lineHeight: '1.65', color: '#cbd5e1' }}>
                <div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '16px' }}>
                    <div>
                      <div style={{ fontSize: '0.78rem', color: '#94a3b8', fontWeight: '600', marginBottom: '6px' }}>SOURCE FRAME (WIDE CCTV)</div>
                      <div style={{ background: '#000', aspectRatio: '16/9', overflow: 'hidden', borderRadius: '14px' }}>
                        <video src={resolveMediaUrl(videoSrc || activeSession?.fallbackBlobUrl)} controls autoPlay loop muted playsInline style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
                      </div>
                    </div>

                    <div>
                      <div style={{ fontSize: '0.78rem', color: '#38bdf8', fontWeight: '600', marginBottom: '6px' }}>KALMAN SMOOTHED ZOOM + CLAHE GRADE</div>
                      <div style={{ background: '#000', aspectRatio: '16/9', overflow: 'hidden', borderRadius: '14px', filter: 'contrast(1.4) brightness(1.1)' }}>
                        <video src={resolveMediaUrl(videoSrc || activeSession?.fallbackBlobUrl)} controls autoPlay loop muted playsInline style={{ width: '100%', height: '100%', objectFit: 'cover', transform: 'scale(1.7)' }} />
                      </div>
                    </div>
                  </div>

                  <p style={{ fontSize: '0.84rem', color: '#94a3b8' }}>
                    The incident crop window applies an exponential moving average (alpha=0.15) over the track union coordinates, preserving a fixed 16:9 aspect ratio and eliminating bounding box jitter. Contrast Limited Adaptive Histogram Equalization (CLAHE) normalizes luminance without clipping sensor highlights.
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </>
  );
}
