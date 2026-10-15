import React, { useState } from 'react';
import { Send, Bot, User, Sparkles, Flame, ZoomIn, FileText } from 'lucide-react';

export default function ChatDrawer({ onExecuteChat, messages, isTyping }) {
  const [inputText, setInputText] = useState('');

  const quickPrompts = [
    { label: "⚡ Summarize Video", query: "Summarize this video, how many people are in it and was anything suspicious?" },
    { label: "🔥 Suspicious Heatmap", query: "Give me a heatmap video of the suspicious activity" },
    { label: "🔍 What happened at 0:26?", query: "What happened at 0:26, provide me screenshot of incident" },
    { label: "👥 Count People", query: "How many unique people appear in the video?" },
    { label: "🚨 Tailgating Query", query: "Show all tailgating events today" }
  ];

  const handleSend = () => {
    if (!inputText.trim()) return;
    onExecuteChat(inputText);
    setInputText('');
  };

  return (
    <div className="glass-panel chat-card">
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '14px', borderBottom: '1px solid var(--glass-border)', paddingBottom: '12px' }}>
        <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'linear-gradient(135deg, #00f2fe, #7928ca)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <Bot size={18} color="#fff" />
        </div>
        <div>
          <h3 style={{ fontSize: '1rem', fontWeight: '700' }}>Ocula Query Intelligence</h3>
          <div style={{ fontSize: '0.72rem', color: '#10b981', display: 'flex', alignItems: 'center', gap: '4px' }}>
            <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#10b981', display: 'inline-block' }}></span>
            Grounded RAG (Zero Hallucination)
          </div>
        </div>
      </div>

      <div className="chat-messages">
        {messages.map((msg, idx) => (
          <div key={idx} className={`chat-bubble ${msg.sender}`}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.72rem', color: msg.sender === 'user' ? '#00f2fe' : '#94a3b8', marginBottom: '4px', fontWeight: '600' }}>
              {msg.sender === 'user' ? <User size={12} /> : <Bot size={12} />}
              {msg.sender === 'user' ? 'OPERATOR' : 'OCULA AGENT'}
            </div>

            <div style={{ whiteSpace: 'pre-line' }}>{msg.text}</div>

            {msg.media_url && (
              <div style={{ marginTop: '10px', borderRadius: '8px', overflow: 'hidden', border: '1px solid rgba(0, 242, 254, 0.3)' }}>
                <video src={msg.media_url.startsWith('http') ? msg.media_url : `http://localhost:8000${msg.media_url}`} controls autoPlay loop muted style={{ width: '100%', display: 'block' }} />
              </div>
            )}

            {msg.keyframe_url && (
              <div style={{ marginTop: '10px', borderRadius: '8px', overflow: 'hidden', border: '1px solid rgba(255, 0, 85, 0.3)' }}>
                <img src={msg.keyframe_url.startsWith('http') ? msg.keyframe_url : `http://localhost:8000${msg.keyframe_url}`} alt="Incident Keyframe" style={{ width: '100%', display: 'block' }} />
              </div>
            )}
          </div>
        ))}
        {isTyping && (
          <div className="chat-bubble bot" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Sparkles size={14} color="#00f2fe" />
            <span style={{ fontSize: '0.82rem', color: '#94a3b8' }}>Querying SQLite, LanceDB & Parquet...</span>
          </div>
        )}
      </div>

      <div className="quick-chips">
        {quickPrompts.map((p, i) => (
          <button key={i} className="chip-btn" onClick={() => onExecuteChat(p.query)}>
            {p.label}
          </button>
        ))}
      </div>

      <div className="chat-input-row">
        <input
          type="text"
          className="chat-input"
          placeholder="Ask anything about the footage..."
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && handleSend()}
        />
        <button className="btn-glass primary" onClick={handleSend} style={{ padding: '0 18px' }}>
          <Send size={16} />
        </button>
      </div>
    </div>
  );
}
