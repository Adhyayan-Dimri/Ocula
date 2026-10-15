import React from 'react';
import { Activity, Cpu, ShieldAlert, Users, Layers, Zap } from 'lucide-react';

export default function TelemetryHUD({ metrics }) {
  const fps = metrics?.fps || 28.5;
  const latency = metrics?.latency_ms || 38.0;
  const activeTracks = metrics?.active_tracks || 0;
  const uniquePeople = metrics?.unique_people || 0;
  const dropped = metrics?.dropped_frames || 0;
  const hardware = metrics?.device_name || "Apple Silicon / GPU";

  return (
    <div className="telemetry-hud">
      <div className="glass-panel metric-pill">
        <div className="metric-label" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Zap size={14} color="#00f2fe" /> Live Framerate
        </div>
        <div className="metric-value cyan">{fps.toFixed(1)} <span style={{ fontSize: '0.8rem', color: '#64748b' }}>FPS</span></div>
      </div>

      <div className="glass-panel metric-pill">
        <div className="metric-label" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Activity size={14} color="#10b981" /> End-to-End Latency
        </div>
        <div className="metric-value emerald">{latency.toFixed(1)} <span style={{ fontSize: '0.8rem', color: '#64748b' }}>ms</span></div>
      </div>

      <div className="glass-panel metric-pill">
        <div className="metric-label" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Layers size={14} color="#f59e0b" /> Active Tracks
        </div>
        <div className="metric-value">{activeTracks}</div>
      </div>

      <div className="glass-panel metric-pill">
        <div className="metric-label" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Users size={14} color="#00f2fe" /> Unique Subjects
        </div>
        <div className="metric-value">{uniquePeople}</div>
      </div>

      <div className="glass-panel metric-pill">
        <div className="metric-label" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Cpu size={14} color="#94a3b8" /> Hardware Tier
        </div>
        <div className="metric-value" style={{ fontSize: '0.95rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {hardware}
        </div>
      </div>

      <div className="glass-panel metric-pill">
        <div className="metric-label" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <ShieldAlert size={14} color={dropped > 0 ? "#ff0055" : "#10b981"} /> Frame Drops
        </div>
        <div className={`metric-value ${dropped > 0 ? "crimson" : "emerald"}`}>{dropped}</div>
      </div>
    </div>
  );
}
