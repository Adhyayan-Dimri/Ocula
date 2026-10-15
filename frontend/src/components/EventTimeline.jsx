import React from 'react';
import { AlertTriangle, Clock, CheckCircle } from 'lucide-react';

export default function EventTimeline({ events, onSelectEvent }) {
  const getBadgeClass = (severity) => {
    if (severity === 'high') return 'badge-high';
    if (severity === 'medium') return 'badge-medium';
    return 'badge-low';
  };

  return (
    <div className="glass-panel timeline-card">
      <div className="timeline-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <AlertTriangle size={18} color="#00f2fe" />
          <h3 style={{ fontSize: '1.05rem', fontWeight: '700' }}>Incident Chronology & Anomaly Feed</h3>
        </div>
        <div className="glass-pill">
          <span>{events?.length || 0} Events Stored in SQLite</span>
        </div>
      </div>

      <div className="timeline-capsules">
        {(!events || events.length === 0) ? (
          <div style={{ padding: '16px', color: '#64748b', fontSize: '0.88rem' }}>
            Awaiting triggers. Play the demo feed or perform an action to populate events.
          </div>
        ) : (
          events.map((evt) => {
            const timeStr = `${Math.floor(evt.t_start / 60).toString().padStart(2, '0')}:${Math.floor(evt.t_start % 60).toString().padStart(2, '0')}`;
            return (
              <div
                key={evt.event_id}
                className="event-capsule"
                onClick={() => onSelectEvent(evt)}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className={`capsule-badge ${getBadgeClass(evt.severity)}`}>
                    {evt.category.replace('_', ' ')}
                  </span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px', fontSize: '0.78rem', color: '#94a3b8' }}>
                    <Clock size={12} /> {timeStr}
                  </div>
                </div>

                <div style={{ fontSize: '0.84rem', color: '#e2e8f0', lineClamp: 2, display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                  {evt.summary}
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.74rem', color: '#64748b', marginTop: '4px' }}>
                  <span>Conf: {(evt.confidence * 100).toFixed(0)}%</span>
                  {evt.needs_review ? (
                    <span style={{ color: '#f59e0b' }}>⚠️ Needs Review</span>
                  ) : (
                    <span style={{ color: '#10b981' }}>✓ Calibrated</span>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
