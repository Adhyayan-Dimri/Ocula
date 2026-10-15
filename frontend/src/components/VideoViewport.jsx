import React, { useRef, useEffect, useState } from 'react';
import { Camera, Play, Eye, Flame, ZoomIn, Sparkles, Film } from 'lucide-react';

export default function VideoViewport({
  videoSrc,
  tracks,
  onSeek,
  onOpenZoom,
  onGenerateHeatmap,
  onSelectVideoClip
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [showOverlays, setShowOverlays] = useState(true);
  const [claheFilter, setClaheFilter] = useState(false);
  const [isWebcamActive, setIsWebcamActive] = useState(false);

  const availableClips = [
    { name: "Clip W001", file: "/w001_converted_3.mp4" },
    { name: "Clip V001 (Assault/Incident)", file: "/v001_converted_3.mp4" },
    { name: "Clip V003 (Suspicious)", file: "/v003_converted_3.mp4" },
    { name: "Clip V006 (Anomaly)", file: "/v006_converted_3.mp4" },
    { name: "Clip V011 (Activity)", file: "/v011_converted_3.mp4" },
    { name: "Clip V026 (Perimeter)", file: "/v026_converted_3.mp4" }
  ];

  // Sync canvas overlay with tracks
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!showOverlays || !tracks || tracks.length === 0) return;

    tracks.forEach((t) => {
      const [x1, y1, x2, y2] = t.box;
      const w = x2 - x1;
      const h = y2 - y1;

      // Color based on category
      let strokeColor = '#00f2fe';
      let fillColor = 'rgba(0, 242, 254, 0.15)';
      if (t.category === 'person_down' || t.category === 'fighting') {
        strokeColor = '#ff0055';
        fillColor = 'rgba(255, 0, 85, 0.25)';
      } else if (t.category === 'suspicious_activity' || t.category === 'tailgating') {
        strokeColor = '#f59e0b';
        fillColor = 'rgba(245, 158, 11, 0.2)';
      }

      // Box
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2;
      ctx.strokeRect(x1, y1, w, h);
      ctx.fillStyle = fillColor;
      ctx.fillRect(x1, y1, w, h);

      // Label Badge
      ctx.fillStyle = strokeColor;
      ctx.fillRect(x1, Math.max(0, y1 - 22), Math.min(Math.max(w, 80), 160), 22);

      ctx.fillStyle = '#05070d';
      ctx.font = 'bold 11px Outfit, sans-serif';
      const label = `ID #${t.id} ${t.category !== 'normal' ? `[${t.category.toUpperCase()}]` : ''}`;
      ctx.fillText(label, x1 + 4, Math.max(14, y1 - 7));
    });
  }, [tracks, showOverlays]);

  const toggleWebcam = async () => {
    if (!isWebcamActive) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
          setIsWebcamActive(true);
        }
      } catch (err) {
        alert("Camera access denied or unavailable: " + err.message);
      }
    } else {
      if (videoRef.current && videoRef.current.srcObject) {
        videoRef.current.srcObject.getTracks().forEach(track => track.stop());
        videoRef.current.srcObject = null;
      }
      setIsWebcamActive(false);
    }
  };

  return (
    <div className="glass-panel" style={{ padding: '16px' }}>
      {/* Dataset Clip Quick Selector Bar */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '12px', overflowX: 'auto', paddingBottom: '4px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '5px', fontSize: '0.78rem', color: '#94a3b8', whiteSpace: 'nowrap', fontWeight: '600' }}>
          <Film size={14} color="#00f2fe" /> DATASET FEEDS:
        </div>
        {availableClips.map((clip, i) => (
          <button
            key={i}
            className={`chip-btn ${videoSrc === clip.file ? 'active' : ''}`}
            style={{
              borderColor: videoSrc === clip.file ? '#00f2fe' : 'rgba(255,255,255,0.08)',
              color: videoSrc === clip.file ? '#00f2fe' : '#94a3b8',
              background: videoSrc === clip.file ? 'rgba(0,242,254,0.12)' : 'rgba(255,255,255,0.04)'
            }}
            onClick={() => onSelectVideoClip(clip.file)}
          >
            {clip.name}
          </button>
        ))}
      </div>

      <div className={`video-card ${claheFilter ? 'clahe-active' : ''}`} style={{
        filter: claheFilter ? 'contrast(1.35) brightness(1.1) saturate(1.2)' : 'none'
      }}>
        <video
          ref={videoRef}
          src={isWebcamActive ? undefined : videoSrc}
          controls
          autoPlay
          loop
          muted
          playsInline
          className="video-element"
        />
        <canvas
          ref={canvasRef}
          width={640}
          height={360}
          className="canvas-overlay"
        />
      </div>

      <div className="controls-bar">
        <button
          className={`btn-glass ${isWebcamActive ? 'active' : ''}`}
          onClick={toggleWebcam}
        >
          <Camera size={16} /> {isWebcamActive ? "Stop Webcam" : "Live Camera"}
        </button>

        <button
          className={`btn-glass ${showOverlays ? 'active' : ''}`}
          onClick={() => setShowOverlays(!showOverlays)}
        >
          <Eye size={16} /> {showOverlays ? "Hide Detections" : "Show BBoxes"}
        </button>

        <button
          className={`btn-glass ${claheFilter ? 'active' : ''}`}
          onClick={() => setClaheFilter(!claheFilter)}
        >
          <Sparkles size={16} /> {claheFilter ? "Normal Optics" : "CLAHE Night Grading"}
        </button>

        <button className="btn-glass" onClick={onGenerateHeatmap}>
          <Flame size={16} color="#ff0055" /> Request Heatmap
        </button>

        <button className="btn-glass" onClick={onOpenZoom}>
          <ZoomIn size={16} color="#00f2fe" /> Zoom Inspector
        </button>
      </div>
    </div>
  );
}
