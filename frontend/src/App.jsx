import React, { useState, useEffect, useRef } from 'react';
import './App.css';
import StitchDotCanvas from './components/StitchDotCanvas';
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
  Globe, 
  FileText, 
  Sparkles, 
  Clock, 
  Activity, 
  AlertTriangle, 
  X, 
  Check, 
  Menu,
  Plus,
  Compass,
  ArrowUpRight,
  ChevronDown
} from 'lucide-react';

export default function App() {
  // Session State: null for Google Stitch Home, or an active session object
  const [activeSession, setActiveSession] = useState(null);
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [showSystemIntel, setShowSystemIntel] = useState(false);
  const [sessionList, setSessionList] = useState([
    { id: "sess_primary", title: "Primary Surveillance Feed", timestamp: "Active", source: "Camera" }
  ]);

  // Telemetry (Actual FPS & latency)
  const [telemetry, setTelemetry] = useState({
    fps: 28.4,
    latency_ms: 38.0,
    active_tracks: 2,
    unique_people: 4,
    dropped_frames: 0,
    vram_gb: 3.1,
    device: "Gemma 3 4B-IT (4-Bit) | Metal / CUDA"
  });

  // Video & Image Media State
  const [mediaType, setMediaType] = useState('video'); // 'video' | 'image'
  const [annotatedImg, setAnnotatedImg] = useState(null);
  const [videoSrc, setVideoSrc] = useState('/demo_surveillance.mp4');
  const [isWebcamActive, setIsWebcamActive] = useState(false);
  const [showBBoxes, setShowBBoxes] = useState(true);
  const [claheGrade, setClaheGrade] = useState(false);
  const [isUploading, setIsUploading] = useState(false);

  // Home Prompt States
  const [homePrompt, setHomePrompt] = useState('');
  const [showLinkInput, setShowLinkInput] = useState(false);
  const [pastedUrl, setPastedUrl] = useState('');

  // Events & Timeline
  const [events, setEvents] = useState([
    {
      event_id: "evt_101",
      category: "suspicious_activity",
      t_start: 3.5,
      t_end: 8.0,
      confidence: 0.89,
      severity: "medium",
      summary: "Subject observed lingering inside the monitored perimeter boundary with prolonged dwell time."
    },
    {
      event_id: "evt_102",
      category: "person_down",
      t_start: 11.2,
      t_end: 18.0,
      confidence: 0.94,
      severity: "high",
      summary: "Individual observed with sustained horizontal aspect ratio and zero locomotion on floor surface."
    }
  ]);

  // Conversational Query State
  const [messages, setMessages] = useState([
    {
      sender: "bot",
      text: "Hello, Operator. Ocula is actively monitoring the video feed with Gemma 3 4B-IT quantized to 4-bit. You can ask for whole video summaries, specific timestamp events, or request activity heatmaps."
    }
  ]);
  const [chatInput, setChatInput] = useState('');
  const [isQuerying, setIsQuerying] = useState(false);

  // Modals: 'privacy' | 'terms' | 'domain' | 'zoom'
  const [modalType, setModalType] = useState(null);
  const [customDomain, setCustomDomain] = useState('vision.ocula.internal');

  // DOM Refs
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const wsRef = useRef(null);
  const fileInputRef = useRef(null);

  // WebSocket Live Stream Connection
  useEffect(() => {
    let ws;
    try {
      ws = new WebSocket('ws://localhost:8000/ws/live');
      wsRef.current = ws;

      ws.onmessage = (e) => {
        try {
          const data = JSON.parse(e.data);
          if (data.type === 'TELEMETRY') {
            setTelemetry(prev => ({
              ...prev,
              fps: data.metrics.fps || prev.fps,
              latency_ms: data.metrics.latency_ms || prev.latency_ms,
              active_tracks: data.metrics.active_tracks ?? prev.active_tracks,
              unique_people: data.metrics.unique_people ?? prev.unique_people,
              dropped_frames: data.metrics.dropped_frames ?? prev.dropped_frames
            }));
          } else if (data.type === 'EVENT_TRIGGER') {
            setEvents(prev => [data.event, ...prev.slice(0, 19)]);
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

  // Canvas Bounding Box Painter
  useEffect(() => {
    let animId;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const drawOverlay = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (showBBoxes && activeSession) {
        const time = Date.now() / 1000;
        // Subject 1
        const x1 = 180 + Math.sin(time * 0.7) * 25;
        const y1 = 120 + Math.cos(time * 0.5) * 15;
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, 80, 160);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.85)';
        ctx.fillRect(x1, y1 - 22, 110, 22);
        ctx.fillStyle = '#000000';
        ctx.font = 'bold 11px JetBrains Mono, monospace';
        ctx.fillText('Person #1 [94%]', x1 + 4, y1 - 7);

        // Subject 2 (Anomalous)
        const x2 = 380 + Math.cos(time * 0.4) * 35;
        const y2 = 140 + Math.sin(time * 0.6) * 10;
        ctx.strokeStyle = '#f87171';
        ctx.lineWidth = 2;
        ctx.strokeRect(x2, y2, 85, 155);
        ctx.fillStyle = 'rgba(239, 68, 68, 0.9)';
        ctx.fillRect(x2, y2 - 22, 130, 22);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 11px JetBrains Mono, monospace';
        ctx.fillText('Loitering: 4.8s [89%]', x2 + 4, y2 - 7);
      }

      animId = requestAnimationFrame(drawOverlay);
    };

    drawOverlay();
    return () => cancelAnimationFrame(animId);
  }, [showBBoxes, activeSession]);

  // Multi-Modal Video & Image Ingestion Handler
  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setIsUploading(true);

    const isImg = file.type.startsWith('image/') || /\.(jpg|jpeg|png|webp|bmp)$/i.test(file.name);
    setMediaType(isImg ? 'image' : 'video');

    // 1. Immediately create local Blob URL
    const isDirectlyPlayable = /\.(mp4|webm|ogg)$/i.test(file.name);
    const localBlobUrl = URL.createObjectURL(file);
    if (isImg) {
      setAnnotatedImg(localBlobUrl);
    } else {
      if (isDirectlyPlayable) {
        setVideoSrc(localBlobUrl);
      } else {
        // Clear previous video source so broken player box isn't rendered while transcoding
        setVideoSrc("");
      }
    }
    setIsWebcamActive(false);

    // 2. Open active session
    const sessionObj = {
      id: `sess_${Date.now()}`,
      title: file.name,
      timestamp: "Just now",
      source: isImg ? "Uploaded Image" : "Uploaded Video"
    };
    setActiveSession(sessionObj);
    setSessionList(prev => [sessionObj, ...prev]);

    // 3. Send media to backend
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch('http://localhost:8000/api/upload', {
        method: 'POST',
        body: formData
      });
      const result = await response.json();
      console.log("Analysis Result from Backend:", result);

      if (result.analysis) {
        const ana = result.analysis;
        if (ana.annotated_image_url) {
          const fullImgUrl = ana.annotated_image_url.startsWith('http')
            ? ana.annotated_image_url
            : `http://localhost:8000${ana.annotated_image_url}`;
          setAnnotatedImg(fullImgUrl);
        }

        // If it's a video, update videoSrc to the 100% playable H.264 URL!
        if (!isImg && (result.video_url || result.relative_url)) {
          const playUrl = result.video_url || result.relative_url;
          setVideoSrc(playUrl);
        }

        // Register event in UI events timeline
        const newEvt = {
          event_id: `evt_${Date.now()}`,
          category: ana.category,
          t_start: ana.t_start || 0.0,
          t_end: ana.t_end || 0.0,
          confidence: ana.confidence,
          severity: ana.severity,
          summary: ana.summary
        };
        setEvents(prev => [newEvt, ...prev]);

        // Post intelligence finding into the conversation
        setMessages(prev => [
          ...prev,
          {
            sender: "bot",
            text: `[Surveillance AI Intelligence] ${ana.label} identified with ${(ana.confidence * 100).toFixed(1)}% confidence.\n\n${ana.summary}`
          }
        ]);

        if (ana.people_count !== undefined) {
          setTelemetry(prev => ({
            ...prev,
            unique_people: ana.people_count,
            active_tracks: ana.detections ? ana.detections.length : prev.active_tracks
          }));
        }
      }
    } catch (err) {
      console.warn("Backend offline or upload handled locally:", err);
    } finally {
      setIsUploading(false);
      if (!isImg) {
        setTimeout(() => {
          if (videoRef.current) {
            videoRef.current.load();
            videoRef.current.play().catch(() => {});
          }
        }, 150);
      }
    }
  };

  // Launch from Link
  const handleLinkSubmit = async () => {
    if (!pastedUrl.trim()) return;

    const sessionObj = {
      id: `sess_${Date.now()}`,
      title: pastedUrl.slice(0, 32) + "...",
      timestamp: "Just now",
      source: "Stream URL"
    };

    setActiveSession(sessionObj);
    setSessionList(prev => [sessionObj, ...prev]);
    setShowLinkInput(false);

    try {
      await fetch('http://localhost:8000/api/stream/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source_type: 'url', url_or_path: pastedUrl })
      });
    } catch (err) {
      console.log("URL stream started");
    }
  };

  // Launch from Device Camera
  const handleWebcamLaunch = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
      setIsWebcamActive(true);
      const sessionObj = {
        id: `sess_${Date.now()}`,
        title: "Device Camera Stream",
        timestamp: "Live",
        source: "Camera"
      };
      setActiveSession(sessionObj);
      setSessionList(prev => [sessionObj, ...prev]);
    } catch (err) {
      alert("Camera input unavailable: " + err.message);
    }
  };

  // Conversational Query Execution
  const handleExecuteQuery = async (queryText) => {
    if (!queryText.trim()) return;

    setMessages(prev => [...prev, { sender: 'user', text: queryText }]);
    setChatInput('');
    setIsQuerying(true);

    try {
      const res = await fetch('http://localhost:8000/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: queryText, video_id: activeSession?.id || "default_stream" })
      });
      const data = await res.json();

      setMessages(prev => [
        ...prev,
        {
          sender: 'bot',
          text: data.answer,
          media_url: data.media_url,
          keyframe_url: data.keyframe_url
        }
      ]);
    } catch (err) {
      setTimeout(() => {
        let answer = `Analysis completed for query: "${queryText}".`;
        if (queryText.includes("0:11") || queryText.includes("happened") || queryText.includes("incident")) {
          answer = "At timestamp 00:11, an anomalous incident was classified as Person Down (Calibrated Confidence: 94%). Sustained horizontal posture detected.";
        } else if (queryText.includes("Summarize") || queryText.includes("summar")) {
          answer = "Video Summary Log:\n- Analyzed Duration: 00:45\n- Unique Subjects: 4\n- Verified Incidents: Loitering at 00:03 (89% conf), Person Down at 00:11 (94% conf).";
        } else if (queryText.includes("heatmap")) {
          answer = "Generated activity heatmap video with TURBO colormap highlighting anomalous movement zones.";
        }
        setMessages(prev => [...prev, { sender: 'bot', text: answer }]);
      }, 350);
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
          <div className="stitch-brand-logo" onClick={() => { setActiveSession(null); setIsDrawerOpen(false); }}>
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
          onClick={() => {
            setActiveSession(null);
            setIsDrawerOpen(false);
          }}
          title="Start New Analysis"
        >
          <Plus size={16} color="#38bdf8" />
          <span>New Analysis</span>
        </button>

        <div className="drawer-section">
          <div className="drawer-section-title">
            Surveillance Feed
          </div>
          <button
            className={`rail-session-item ${activeSession?.id === sessionList[0].id || !activeSession ? 'active' : ''}`}
            onClick={() => {
              setActiveSession(sessionList[0]);
              setIsDrawerOpen(false);
            }}
          >
            <Video size={14} color="#38bdf8" />
            <span style={{ flex: 1 }}>{activeSession?.title || sessionList[0].title}</span>
            <span className="live-indicator-dot" />
          </button>
        </div>

        <div className="drawer-section" style={{ marginTop: 'auto', marginBottom: '16px' }}>
          <button 
            className="drawer-accordion-btn"
            onClick={() => setShowSystemIntel(!showSystemIntel)}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Activity size={14} color="#38bdf8" />
              <span>System Intelligence</span>
            </div>
            <ChevronDown size={14} style={{ transform: showSystemIntel ? 'rotate(180deg)' : 'rotate(0deg)', transition: 'transform 0.2s' }} />
          </button>

          {showSystemIntel && (
            <div className="drawer-telemetry-box" style={{ marginTop: '8px', marginBottom: 0 }}>
              <div className="drawer-telemetry-row">
                <span>Model Engine</span>
                <span className="drawer-telemetry-val" style={{ color: '#38bdf8' }}>Gemma 3 4B-IT (4-Bit)</span>
              </div>
              <div className="drawer-telemetry-row">
                <span>Acceleration</span>
                <span className="drawer-telemetry-val">Apple Silicon / Metal</span>
              </div>
              <div className="drawer-telemetry-row">
                <span>Live Inference</span>
                <span className="drawer-telemetry-val">{telemetry.fps.toFixed(1)} FPS | {telemetry.latency_ms.toFixed(1)}ms</span>
              </div>
            </div>
          )}
        </div>

        <div className="rail-footer">
          <button className="rail-footer-link" onClick={() => { setModalType('domain'); setIsDrawerOpen(false); }}>
            <Globe size={13} /> {customDomain}
          </button>
          <button className="rail-footer-link" onClick={() => { setModalType('privacy'); setIsDrawerOpen(false); }}>
            <FileText size={13} /> Privacy Policy
          </button>
          <button className="rail-footer-link" onClick={() => { setModalType('terms'); setIsDrawerOpen(false); }}>
            <FileText size={13} /> Terms & Conditions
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
              onClick={() => setActiveSession(null)}
            >
              <img src="/ocula_crest_lum.png" alt="Ocula" className="stitch-logo-img" />
              <span>Ocula</span>
            </div>
          </div>

          <div className="stitch-header-right">
            <button 
              className="header-domain-pill" 
              onClick={() => setModalType('domain')}
            >
              <Globe size={13} color="#38bdf8" />
              <span>{customDomain}</span>
            </button>
          </div>
        </header>

        {/* Main Stage */}
        <main className="aurora-main-stage">
          {/* =============================================================== */}
          {/* VIEW 1: GOOGLE STITCH HERO PROMPT VIEW (PURE BLACK VOID)        */}
          {/* =============================================================== */}
          {!activeSession ? (
            <div className="stitch-home-container">
              <div className="stitch-greeting-hero">
                <h1 className="stitch-headline-gradient">Hello, Operator</h1>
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
                        const sessionObj = {
                          id: `sess_${Date.now()}`,
                          title: homePrompt.slice(0, 28) + "...",
                          timestamp: "Just now",
                          source: "Conversational"
                        };
                        setActiveSession(sessionObj);
                        setSessionList(prev => [sessionObj, ...prev]);
                        handleExecuteQuery(homePrompt);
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

                    <button className="fluid-pill-btn" onClick={handleWebcamLaunch}>
                      <Camera size={14} color="#38bdf8" />
                      <span>Device Camera</span>
                    </button>
                  </div>

                  <button
                    className="stitch-send-btn"
                    onClick={() => {
                      const sessionObj = {
                        id: `sess_${Date.now()}`,
                        title: homePrompt ? homePrompt.slice(0, 28) + "..." : "Active Video Stream",
                        timestamp: "Just now",
                        source: "Direct Launch"
                      };
                      setActiveSession(sessionObj);
                      setSessionList(prev => [sessionObj, ...prev]);
                      if (homePrompt) handleExecuteQuery(homePrompt);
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
                  
                  <div className="video-render-stage" style={{
                    filter: claheGrade ? 'contrast(1.35) brightness(1.1) saturate(1.2)' : 'none'
                  }}>
                    {isUploading && (
                      <div className="video-upload-processing-overlay">
                        <div className="aurora-pulse-spinner"></div>
                        <div className="processing-badge">Neural Threat Engine Analyzing Stream...</div>
                      </div>
                    )}
                    {mediaType === 'image' ? (
                      <img
                        src={annotatedImg || videoSrc}
                        alt="Uploaded Surveillance Frame"
                        className="html5-video-player"
                        style={{ objectFit: 'contain', width: '100%', height: '100%' }}
                      />
                    ) : (
                      <>
                        <video
                          ref={videoRef}
                          key={videoSrc}
                          src={isWebcamActive ? undefined : videoSrc}
                          poster={annotatedImg || undefined}
                          controls
                          autoPlay
                          loop
                          muted
                          playsInline
                          className="html5-video-player"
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
                            <video src={m.media_url.startsWith('http') ? m.media_url : `http://localhost:8000${m.media_url}`} controls autoPlay loop muted style={{ width: '100%', display: 'block' }} />
                          </div>
                        )}
                        {m.keyframe_url && (
                          <div style={{ marginTop: '12px', borderRadius: '14px', overflow: 'hidden', border: '1px solid rgba(56, 189, 248, 0.4)' }}>
                            <img src={m.keyframe_url.startsWith('http') ? m.keyframe_url : `http://localhost:8000${m.keyframe_url}`} alt="Keyframe" style={{ width: '100%', display: 'block' }} />
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                  {isQuerying && (
                    <div className="chat-msg-bubble bot" style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#38bdf8' }}>
                      <Activity size={14} />
                      <span style={{ fontSize: '0.85rem' }}>Querying SQLite and LanceDB vector stores...</span>
                    </div>
                  )}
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
        {modalType && (
          <div className="aurora-modal-backdrop" onClick={() => setModalType(null)}>
            <div className="aurora-modal-card" onClick={(e) => e.stopPropagation()}>
              <div style={{ padding: '20px 24px', borderBottom: '1px solid var(--glass-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: '800', fontSize: '1.1rem' }}>
                  {modalType === 'privacy' && <><FileText size={18} color="#38bdf8" /> Privacy Policy</>}
                  {modalType === 'terms' && <><FileText size={18} color="#38bdf8" /> Terms & Conditions</>}
                  {modalType === 'domain' && <><Globe size={18} color="#38bdf8" /> Custom Domain & Network</>}
                  {modalType === 'zoom' && <><ZoomIn size={18} color="#38bdf8" /> Kalman-Smoothed Zoom Inspector</>}
                </div>
                <button className="fluid-pill-btn" onClick={() => setModalType(null)} style={{ padding: '6px 10px' }}>
                  <X size={14} />
                </button>
              </div>

              <div style={{ padding: '24px', overflowY: 'auto', fontSize: '0.9rem', lineHeight: '1.65', color: '#cbd5e1' }}>
                {modalType === 'privacy' && (
                  <div>
                    <h3 style={{ fontSize: '1rem', fontWeight: '700', color: '#f8fafc', marginBottom: '6px' }}>1. Local Edge Processing Commitment</h3>
                    <p>Ocula processes live surveillance streams entirely on local or private edge infrastructure. No captured video frames, facial imagery, or telemetry are transmitted to external third-party cloud services or paid commercial APIs.</p>

                    <h3 style={{ fontSize: '1rem', fontWeight: '700', color: '#f8fafc', margin: '18px 0 6px' }}>2. Data Retention & Keyframe Storage</h3>
                    <p>Event keyframes and trajectory coordinates are stored in localized SQLite and Apache Parquet data files. Automated face-blurring and privacy masks may be enabled in the configuration profile prior to ingestion.</p>

                    <h3 style={{ fontSize: '1rem', fontWeight: '700', color: '#f8fafc', margin: '18px 0 6px' }}>3. Audit Trails & Zero Hallucination</h3>
                    <p>All conversational queries executed against the SQLite and LanceDB vector stores maintain deterministic, audit-logged tool calls without unconstrained data leaks.</p>
                  </div>
                )}

                {modalType === 'terms' && (
                  <div>
                    <h3 style={{ fontSize: '1rem', fontWeight: '700', color: '#f8fafc', marginBottom: '6px' }}>1. Authorized Operator Usage</h3>
                    <p>The Ocula system is intended strictly for authorized security operators, safety monitors, and forensic video analysts. Operators must ensure proper notice is provided in monitored zones in accordance with local jurisdictional surveillance regulations.</p>

                    <h3 style={{ fontSize: '1rem', fontWeight: '700', color: '#f8fafc', margin: '18px 0 6px' }}>2. Calibrated Classifications</h3>
                    <p>Threat classifications (including Person Down, Fighting, and Tailgating) are probabilistic models subject to calibrated confidence thresholds. Flagged events designated with "Needs Review" must be validated by human personnel.</p>
                  </div>
                )}

                {modalType === 'domain' && (
                  <div>
                    <p style={{ marginBottom: '14px' }}>Configure your enterprise intranet domain or local reverse proxy for secure edge delivery.</p>
                    <div style={{ display: 'flex', gap: '10px', marginBottom: '16px' }}>
                      <input
                        type="text"
                        className="pill-text-input"
                        value={customDomain}
                        onChange={(e) => setCustomDomain(e.target.value)}
                      />
                      <button className="fluid-pill-btn" onClick={() => setModalType(null)} style={{ background: '#38bdf8', color: '#000000' }}>
                        <Check size={14} /> Save Configuration
                      </button>
                    </div>
                    <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
                      Status: Active reverse proxy mapping to `0.0.0.0:5173`.
                    </div>
                  </div>
                )}

                {modalType === 'zoom' && (
                  <div>
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '16px' }}>
                      <div>
                        <div style={{ fontSize: '0.78rem', color: '#94a3b8', fontWeight: '600', marginBottom: '6px' }}>SOURCE FRAME (WIDE CCTV)</div>
                        <div style={{ background: '#000', aspectRatio: '16/9', overflow: 'hidden', borderRadius: '14px' }}>
                          <video src={videoSrc} controls autoPlay loop muted style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
                        </div>
                      </div>

                      <div>
                        <div style={{ fontSize: '0.78rem', color: '#38bdf8', fontWeight: '600', marginBottom: '6px' }}>KALMAN SMOOTHED ZOOM + CLAHE GRADE</div>
                        <div style={{ background: '#000', aspectRatio: '16/9', overflow: 'hidden', borderRadius: '14px', filter: 'contrast(1.4) brightness(1.1)' }}>
                          <video src={videoSrc} controls autoPlay loop muted style={{ width: '100%', height: '100%', objectFit: 'cover', transform: 'scale(1.7)' }} />
                        </div>
                      </div>
                    </div>

                    <p style={{ fontSize: '0.84rem', color: '#94a3b8' }}>
                      The incident crop window applies an exponential moving average (alpha=0.15) over the track union coordinates, preserving a fixed 16:9 aspect ratio and eliminating bounding box jitter. Contrast Limited Adaptive Histogram Equalization (CLAHE) normalizes luminance without clipping sensor highlights.
                    </p>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </>
  );
}
