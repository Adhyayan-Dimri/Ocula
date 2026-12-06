import React from 'react';
import { X, ZoomIn, ShieldCheck, Sparkles } from 'lucide-react';
import { resolveMediaUrl } from '../config';

export default function ZoomInspectorModal({ isOpen, onClose, event, videoSrc }) {
  if (!isOpen) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="glass-panel modal-content" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <ZoomIn size={22} color="#00f2fe" />
            <h2 style={{ fontSize: '1.3rem', fontWeight: '800' }}>
              Incident Zoom & CLAHE Inspector
            </h2>
          </div>
          <button className="btn-glass" onClick={onClose} style={{ padding: '6px 12px' }}>
            <X size={18} />
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '20px' }}>
          <div>
            <div style={{ fontSize: '0.82rem', color: '#94a3b8', marginBottom: '8px', fontWeight: '600' }}>
              SOURCE RESOLUTION (WIDE CCTV)
            </div>
            <div className="video-card" style={{ aspectRatio: '16/9' }}>
              <video src={videoSrc} controls autoPlay loop muted className="video-element" />
            </div>
          </div>

          <div>
            <div style={{ fontSize: '0.82rem', color: '#00f2fe', marginBottom: '8px', fontWeight: '600', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <Sparkles size={14} /> KALMAN-SMOOTHED CROP (CLAHE ENHANCED)
            </div>
            <div className="video-card" style={{ aspectRatio: '16/9', overflow: 'hidden' }}>
              {event?.keyframe_path ? (
                <img
                  src={event.keyframe_path.startsWith('http') ? resolveMediaUrl(event.keyframe_path) : resolveMediaUrl(`/api/media/keyframes/${event.keyframe_path.split('/').pop()}`)}
                  alt="Incident Zoom Crop"
                  style={{ width: '100%', height: '100%', objectFit: 'cover', transform: 'scale(1.4)' }}
                />
              ) : (
                <video
                  src={videoSrc}
                  controls
                  autoPlay
                  loop
                  muted
                  className="video-element"
                  style={{ transform: 'scale(1.65)' }}
                />
              )}
            </div>
          </div>
        </div>

        {event && (
          <div className="glass-panel" style={{ padding: '16px', background: 'rgba(255, 255, 255, 0.02)' }}>
            <div style={{ display: 'flex', gap: '14px', alignItems: 'center', marginBottom: '8px' }}>
              <span className="capsule-badge badge-high">{event.category}</span>
              <span style={{ fontSize: '0.85rem', color: '#64748b' }}>
                Event ID: <code>{event.event_id}</code> | Time: {event.t_start}s - {event.t_end}s
              </span>
              <span style={{ fontSize: '0.85rem', color: '#10b981', display: 'flex', alignItems: 'center', gap: '4px' }}>
                <ShieldCheck size={14} /> Calibrated Confidence: {(event.confidence * 100).toFixed(0)}%
              </span>
            </div>
            <p style={{ fontSize: '0.92rem', color: '#cbd5e1', lineHeight: '1.5' }}>
              {event.summary}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
