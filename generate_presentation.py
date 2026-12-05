import os
import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Color Palette (Ocula Cybernetic / Aurora Palette)
    C_BG = RGBColor(7, 11, 20)           # Deep Obsidian #070B14
    C_CARD = RGBColor(15, 23, 42)        # Navy Card #0F172A
    C_CARD_BORDER = RGBColor(30, 41, 59) # Slate Border #1E293B
    C_CYAN = RGBColor(56, 189, 248)      # Electric Cyan #38BDF8
    C_EMERALD = RGBColor(52, 211, 153)   # Aurora Emerald #34D399
    C_INDIGO = RGBColor(129, 140, 248)   # Neon Indigo #818CF8
    C_TEXT_WHITE = RGBColor(248, 250, 252) # White #F8FAFC
    C_TEXT_MUTED = RGBColor(148, 163, 184) # Slate Muted #94A3B8
    C_HIGHLIGHT = RGBColor(251, 146, 60) # Amber Alert #FB923C

    base_dir = Path(__file__).resolve().parent
    logo_path = base_dir / "frontend" / "public" / "ocula_crest_lum.png"
    if not logo_path.exists():
        logo_path = base_dir / "Logo.png"

    def apply_bg(slide):
        bg_shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
        bg_shape.fill.solid()
        bg_shape.fill.fore_color.rgb = C_BG
        bg_shape.line.color.rgb = C_BG
        return bg_shape

    def add_header(slide, title_text, category_tag="OCULA SURVEILLANCE INTELLIGENCE"):
        # Category Tag
        tag_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(10), Inches(0.35))
        tf_tag = tag_box.text_frame
        tf_tag.word_wrap = True
        p_tag = tf_tag.paragraphs[0]
        p_tag.text = category_tag.upper()
        p_tag.font.name = "Arial"
        p_tag.font.size = Pt(11)
        p_tag.font.bold = True
        p_tag.font.color.rgb = C_CYAN

        # Title
        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.5), Inches(0.7))
        tf_title = title_box.text_frame
        tf_title.word_wrap = True
        p_title = tf_title.paragraphs[0]
        p_title.text = title_text
        p_title.font.name = "Arial"
        p_title.font.size = Pt(26)
        p_title.font.bold = True
        p_title.font.color.rgb = C_TEXT_WHITE

        # Subtle Cyan accent line
        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.5), Inches(11.733), Inches(0.025))
        line.fill.solid()
        line.fill.fore_color.rgb = C_CYAN
        line.line.color.rgb = C_CYAN

    def add_card(slide, left, top, width, height, title="", subtitle="", bg_color=C_CARD, border_color=C_CARD_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        card.line.color.rgb = border_color
        card.line.width = Pt(1.2)
        
        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.25)
        tf.margin_right = Inches(0.25)
        tf.margin_top = Inches(0.22)
        tf.margin_bottom = Inches(0.2)
        
        if title:
            p_t = tf.paragraphs[0]
            p_t.text = title
            p_t.font.name = "Arial"
            p_t.font.size = Pt(16)
            p_t.font.bold = True
            p_t.font.color.rgb = C_CYAN
            
        if subtitle:
            p_s = tf.add_paragraph()
            p_s.text = subtitle
            p_s.font.name = "Arial"
            p_s.font.size = Pt(11)
            p_s.font.color.rgb = C_TEXT_MUTED
            p_s.space_before = Pt(4)
            p_s.space_after = Pt(8)
            
        return card

    # ==========================================
    # SLIDE 1: TITLE SLIDE (HERO)
    # ==========================================
    s1 = prs.slides.add_slide(blank_layout)
    apply_bg(s1)

    # Ambient Accent Glow Shape
    glow = s1.shapes.add_shape(MSO_SHAPE.OVAL, Inches(3.5), Inches(1.0), Inches(6.33), Inches(5.5))
    glow.fill.solid()
    glow.fill.fore_color.rgb = RGBColor(14, 30, 58)
    glow.line.fill.background()

    # Ocula Logo Image
    if logo_path.exists():
        s1.shapes.add_picture(str(logo_path), Inches(1.0), Inches(2.2), width=Inches(2.6), height=Inches(2.6))

    # Main Hero Title
    hero_box = s1.shapes.add_textbox(Inches(3.9), Inches(1.8), Inches(8.8), Inches(4.5))
    tf1 = hero_box.text_frame
    tf1.word_wrap = True

    p_badge = tf1.paragraphs[0]
    p_badge.text = "NEXT-GENERATION EDGE AI SURVEILLANCE INTELLIGENCE"
    p_badge.font.name = "Arial"
    p_badge.font.size = Pt(12)
    p_badge.font.bold = True
    p_badge.font.color.rgb = C_CYAN
    p_badge.space_after = Pt(10)

    p_title = tf1.add_paragraph()
    p_title.text = "OCULA"
    p_title.font.name = "Arial"
    p_title.font.size = Pt(54)
    p_title.font.bold = True
    p_title.font.color.rgb = C_TEXT_WHITE

    p_sub = tf1.add_paragraph()
    p_sub.text = "Real-Time Video Event Summarisation, Neural Threat Classification & Conversational RAG"
    p_sub.font.name = "Arial"
    p_sub.font.size = Pt(18)
    p_sub.font.bold = True
    p_sub.font.color.rgb = C_EMERALD
    p_sub.space_before = Pt(8)
    p_sub.space_after = Pt(14)

    p_desc = tf1.add_paragraph()
    p_desc.text = "100% On-Premise / Edge Multi-Modal Vision System • Zero Cloud API Dependency • 5-Tier Early-Exit Cascade • Sub-Second Anomaly Alerting"
    p_desc.font.name = "Arial"
    p_desc.font.size = Pt(13)
    p_desc.font.color.rgb = C_TEXT_MUTED
    p_desc.space_after = Pt(28)

    p_author = tf1.add_paragraph()
    p_author.text = "Project Team: Adhyayan Dimri & Engineering Team | Built with PyTorch, YOLO11, MobileNetV3 & FastAPI"
    p_author.font.name = "Arial"
    p_author.font.size = Pt(11)
    p_author.font.color.rgb = C_INDIGO

    # ==========================================
    # SLIDE 2: THE PROBLEM STATEMENT
    # ==========================================
    s2 = prs.slides.add_slide(blank_layout)
    apply_bg(s2)
    add_header(s2, "The Critical Surveillance Dilemma: Data Drowning vs. Operator Fatigue", "INDUSTRY CHALLENGE & MOTIVATION")

    col_w = Inches(3.64)
    gap = Inches(0.4)
    top_pos = Inches(1.8)
    h_pos = Inches(5.0)

    # Card 1: The Human Bottleneck
    c1 = add_card(s2, Inches(0.8), top_pos, col_w, h_pos, "1. Operator Cognitive Fatigue", "Human attention plummets rapidly")
    tf = c1.text_frame
    bullets = [
        "99.2% of surveillance video streams show ordinary, uninteresting activity.",
        "After only 20 minutes of monitoring split-screens, operator detection accuracy drops by up to 95%.",
        "Critical threats (violence, intrusions, weapons) unfold in seconds and go unnoticed until after the incident.",
        "Post-event investigations require hours of manual, painstaking timeline scrubbing."
    ]
    for b in bullets:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    # Card 2: The Cloud AI Trap
    c2 = add_card(s2, Inches(0.8) + col_w + gap, top_pos, col_w, h_pos, "2. Cloud AI Privacy & Cost Trap", "Bandwidth and data sovereignty barrier")
    tf = c2.text_frame
    bullets2 = [
        "Streaming multiple 4K/1080p security streams to cloud LLM APIs consumes prohibitive uplink bandwidth.",
        "Cloud API token billing scales exponentially with 24/7 video processing ($1,000s/month/camera).",
        "Strict enterprise compliance (GDPR, HIPAA, NDA) prohibits transmitting raw internal feeds to third-party clouds.",
        "Cloud network latency (>2.5s) eliminates real-time active threat interception."
    ]
    for b in bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    # Card 3: The Traditional VMS Failure
    c3 = add_card(s2, Inches(0.8) + (col_w + gap)*2, top_pos, col_w, h_pos, "3. Traditional VMS Inadequacy", "Pixel motion triggers false alarms")
    tf = c3.text_frame
    bullets3 = [
        "Legacy motion sensors trigger on weather, shadows, headlights, and harmless animals.",
        "Security operators turn off alerts due to false alarm fatigue.",
        "No conversational capability: operators cannot ask 'Where did the person in the red jacket go?'.",
        "Siloed footage lacks vector grounding, trajectory heatmaps, or automated forensic evidence capture."
    ]
    for b in bullets3:
        p = tf.add_paragraph()
        p.text = "• " + b
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    # ==========================================
    # SLIDE 3: THE OCULA SOLUTION ARCHITECTURE
    # ==========================================
    s3 = prs.slides.add_slide(blank_layout)
    apply_bg(s3)
    add_header(s3, "Ocula Paradigm: 5-Tier Early-Exit Intelligent Edge Cascade", "SYSTEM ARCHITECTURE")

    # 5 Tiers horizontal pipeline
    tier_w = Inches(2.2)
    tier_gap = Inches(0.18)
    tier_top = Inches(1.8)
    tier_h = Inches(4.9)

    tiers = [
        ("Tier 0: Ingestion", "Universal Feed & Ring Buffer", [
            "25+ FPS hardware decoding",
            "Webcam, RTSP, YouTube, Drive",
            "Native FFmpeg H.264 transcode",
            "Bounded zero-drop ring buffer"
        ], C_CARD, C_CYAN),
        ("Tier 1: Perception", "YOLO11 + ByteTrack", [
            "Real-time object detection",
            "Kalman filter track association",
            "Unique ID persistence",
            "4.55 ms median inference"
        ], C_CARD, C_CYAN),
        ("Tier 2: Rules Engine", "Explainable Spatio-Temporal", [
            "Person-down aspect ratio (<0.8)",
            "Loitering dwell time (>15s)",
            "Restricted tripwire crossing",
            "0.30 ms execution time"
        ], C_CARD, C_EMERALD),
        ("Tier 3: Neural Threat", "MobileNetV3 5-Class", [
            "Trained on SCVD & UCF-Crime",
            "87.32% validation accuracy",
            "Violence, Weapons, Burglary",
            "8.2 ms execution on Apple MPS"
        ], C_CARD, C_HIGHLIGHT),
        ("Tier 4: RAG Store", "Vector Embeddings & Chatbot", [
            "Platt scaled calibration",
            "SQLite structured event log",
            "LanceDB semantic vector index",
            "Grounded conversational agent"
        ], C_CARD, C_INDIGO),
    ]

    for idx, (t_name, t_sub, items, bg_c, border_c) in enumerate(tiers):
        left_pos = Inches(0.8) + idx * (tier_w + tier_gap)
        c = add_card(s3, left_pos, tier_top, tier_w, tier_h, t_name, t_sub, bg_c, border_c)
        tf = c.text_frame
        for item in items:
            p = tf.add_paragraph()
            p.text = "✓ " + item
            p.font.name = "Arial"
            p.font.size = Pt(11)
            p.font.color.rgb = C_TEXT_WHITE
            p.space_after = Pt(6)

    # Cascade note at bottom
    c_note = s3.shapes.add_textbox(Inches(0.8), Inches(6.8), Inches(11.733), Inches(0.45))
    p_n = c_note.text_frame.paragraphs[0]
    p_n.text = "⚡ CASCADE EFFICIENCY: 98.0% of ordinary frames exit at Tier 1/2 without waking heavy neural classification, preserving 28.4 FPS edge throughput."
    p_n.font.name = "Arial"
    p_n.font.size = Pt(11)
    p_n.font.bold = True
    p_n.font.color.rgb = C_EMERALD

    # ==========================================
    # SLIDE 4: DEEP NEURAL THREAT CLASSIFIER
    # ==========================================
    s4 = prs.slides.add_slide(blank_layout)
    apply_bg(s4)
    add_header(s4, "Neural Threat Engine: Trained on SCVD & UCF-Crime Datasets", "MACHINE LEARNING CORE")

    # Left Card: Training Methodology & Specs
    c_train = add_card(s4, Inches(0.8), Inches(1.8), Inches(5.6), Inches(4.9), "Trained Model Specifications", "Lightweight edge neural architecture")
    tf = c_train.text_frame
    train_points = [
        ("Base Backbone", "MobileNetV3-Large with hard-swish activations"),
        ("Trained Checkpoint", "threat_classifier.pt (Only 14.3 MB - ultra-portable)"),
        ("Hardware Acceleration", "Apple Silicon Metal Performance Shaders (MPS) & CUDA"),
        ("Training Accuracy", "99.91% convergence on extracted surveillance frames"),
        ("Validation Accuracy", "87.32% generalization across unseen real CCTV test cuts"),
        ("Inference Latency", "8.2 ms per sampled keyframe on Apple M-Series chips"),
        ("Temporal Pooling", "Peak-threat window tracking across multi-second video bursts")
    ]
    for label, val in train_points:
        p = tf.add_paragraph()
        p.text = f"• {label}: "
        p.font.name = "Arial"
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_CYAN
        
        run = p.add_run()
        run.text = val
        run.font.bold = False
        run.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(6)

    # Right Card: 5 Threat Classes & Distribution
    c_classes = add_card(s4, Inches(6.8), Inches(1.8), Inches(5.733), Inches(4.9), "5-Class Anomaly Taxonomy", "Real-world incident coverage")
    tf2 = c_classes.text_frame
    classes = [
        ("Normal Surveillance", "Pedestrians walking, routine vehicle transit, authorized entry", C_EMERALD),
        ("Violence & Fighting", "Physical altercation, street brawls, bodily assault, wrestling", C_HIGHLIGHT),
        ("Weaponized Threats", "Holstered/drawn firearms, armed confrontation, melee attacks", C_HIGHLIGHT),
        ("Property Crime / Intrusion", "Burglary, forced entry, fence jumping, vandalism, shoplifting", C_CYAN),
        ("Environmental Hazards", "Sudden smoke plumes, fires, industrial leaks, unattended spills", C_INDIGO),
    ]
    for c_title, c_desc, color in classes:
        p1 = tf2.add_paragraph()
        p1.text = "🚨 " + c_title
        p1.font.name = "Arial"
        p1.font.size = Pt(13)
        p1.font.bold = True
        p1.font.color.rgb = color
        p1.space_before = Pt(6)
        
        p2 = tf2.add_paragraph()
        p2.text = c_desc
        p2.font.name = "Arial"
        p2.font.size = Pt(10)
        p2.font.color.rgb = C_TEXT_MUTED
        p2.space_after = Pt(6)

    # ==========================================
    # SLIDE 5: UNIVERSAL VIDEO INGESTION & TRANSCODING
    # ==========================================
    s5 = prs.slides.add_slide(blank_layout)
    apply_bg(s5)
    add_header(s5, "High-Throughput Universal Ingestion & Instant H.264 Transcoding", "VIDEO PROCESSING PIPELINE")

    c_p1 = add_card(s5, Inches(0.8), Inches(1.8), Inches(3.64), Inches(4.9), "1. Universal Ingest Sources", "Any camera, any format")
    tf = c_p1.text_frame
    pts = [
        "Local CCTV files (.avi, .mp4, .mov, .mkv, .webm)",
        "Single image forensic analysis (.jpg, .png, .webp)",
        "Direct RTSP/HLS IP camera network streams",
        "Public links via yt-dlp (YouTube & Google Drive)",
        "Live device webcam & mobile streaming via WebSockets"
    ]
    for pt in pts:
        p = tf.add_paragraph()
        p.text = "→ " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    c_p2 = add_card(s5, Inches(4.84), Inches(1.8), Inches(3.64), Inches(4.9), "2. Hardware H.264 Engine", "Solving browser codec rejection")
    tf = c_p2.text_frame
    pts2 = [
        "Surveillance dataset clips (e.g. SCVD .avi) fail in standard HTML5 browser players.",
        "Integrated native Apple Silicon FFmpeg v7.1 via imageio-ffmpeg.",
        "Automatic background transcoding to H.264 ultrafast (pix_fmt yuv420p, +faststart).",
        "Transcodes 30-second surveillance clips in ~0.35s with zero perceptual quality degradation.",
        "FastAPI byte-range HTTP streaming allows instant timeline scrubbing & seeking."
    ]
    for pt in pts2:
        p = tf.add_paragraph()
        p.text = "→ " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    c_p3 = add_card(s5, Inches(8.88), Inches(1.8), Inches(3.64), Inches(4.9), "3. Forensic Peak Keyframing", "Instant visual threat confirmation")
    tf = c_p3.text_frame
    pts3 = [
        "Temporal anomaly engine scans incoming frames for highest classification confidence.",
        "Extracts peak threat keyframe with active YOLO bounding boxes.",
        "Immediately rendered as video poster preview on workstation dashboard.",
        "Synced to live events timeline so operators see the exact threat instant in one click."
    ]
    for pt in pts3:
        p = tf.add_paragraph()
        p.text = "→ " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    # ==========================================
    # SLIDE 6: ADVANCED FORENSIC TOOLS
    # ==========================================
    s6 = prs.slides.add_slide(blank_layout)
    apply_bg(s6)
    add_header(s6, "Edge Forensics: Zero Re-Inference Heatmaps & Kalman Incident Zoom", "FORENSIC VIDEO TOOLS")

    c_hm = add_card(s6, Inches(0.8), Inches(1.8), Inches(5.6), Inches(4.9), "Zero Re-Inference Activity Heatmap", "High-efficiency behavioral pattern mapping")
    tf = c_hm.text_frame
    hm_pts = [
        "Traditional heatmaps re-run deep object detection on every frame, taking minutes.",
        "Ocula logs per-frame bounding box coordinates to Apache Parquet files during live playback.",
        "Heatmap generator queries Parquet tracks in milliseconds without running AI models again.",
        "Applies Gaussian decay kernels and OpenCV TURBO colormap blended over wide CCTV views.",
        "Preserves original audio track and exports seamless MP4 visualization."
    ]
    for pt in hm_pts:
        p = tf.add_paragraph()
        p.text = "🔥 " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    c_zm = add_card(s6, Inches(6.8), Inches(1.8), Inches(5.733), Inches(4.9), "Kalman Zoom & Low-Light CLAHE Grade", "Jitter-free incident inspection")
    tf = c_zm.text_frame
    zm_pts = [
        "Raw detection bounding boxes bounce erratically between frames due to camera noise.",
        "Kalman-smoothed incident crop window applies exponential moving average (alpha=0.15).",
        "Enforces strict 16:9 cinema aspect ratio focused entirely on the threat actors.",
        "Contrast Limited Adaptive Histogram Equalization (CLAHE) on LAB luminance channels.",
        "Reveals hidden details in dark night footage without blowing out headlights or sensor glare."
    ]
    for pt in zm_pts:
        p = tf.add_paragraph()
        p.text = "🔍 " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    # ==========================================
    # SLIDE 7: GROUNDED CONVERSATIONAL RAG CHATBOT
    # ==========================================
    s7 = prs.slides.add_slide(blank_layout)
    apply_bg(s7)
    add_header(s7, "Grounded Multimodal RAG: Talk to Surveillance Footage", "CONVERSATIONAL INTELLIGENCE")

    c_rag = add_card(s7, Inches(0.8), Inches(1.8), Inches(5.6), Inches(4.9), "Deterministic Tool-Calling Agent", "Zero hallucinations, 100% evidence-backed")
    tf = c_rag.text_frame
    rag_pts = [
        ("Structured Tool Execution", "Agent routes queries to SQLite events & LanceDB vectors instead of guessing."),
        ("Temporal Timestamp Queries", "Operator: 'What happened at 0:11?' → Returns event description, confidence & instant clip."),
        ("Telemetry Aggregation", "Operator: 'How many unique people entered?' → Reads ByteTrack global track IDs."),
        ("Multi-Modal Visual Retrieval", "Embeds frame descriptions and text queries into shared semantic vector space."),
        ("Evidence Hyperlinks", "Every response provides direct click-to-timestamp video navigation.")
    ]
    for h, b in rag_pts:
        p = tf.add_paragraph()
        p.text = f"💬 {h}: "
        p.font.name = "Arial"
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_CYAN
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(8)

    c_dialogue = add_card(s7, Inches(6.8), Inches(1.8), Inches(5.733), Inches(4.9), "Live Conversational Dialogue Example", "Real operator interaction")
    tf = c_dialogue.text_frame
    dialogues = [
        ("Operator", "Did any suspicious activity or fighting occur in the warehouse?"),
        ("Ocula AI", "Affirmative. At timestamp 0:06.0, Property Crime / Intrusion was identified with 88.7% confidence involving 7 tracked individuals."),
        ("Operator", "Generate an activity heatmap and zoom into the main entrance."),
        ("Ocula AI", "Heatmap generated via Parquet tracks. Kalman-smoothed zoom window ready with CLAHE enhancement applied.")
    ]
    for speaker, msg in dialogues:
        p1 = tf.add_paragraph()
        p1.text = f"[{speaker.upper()}]"
        p1.font.name = "Arial"
        p1.font.size = Pt(10)
        p1.font.bold = True
        p1.font.color.rgb = C_CYAN if speaker == "Operator" else C_EMERALD
        p1.space_before = Pt(4)
        
        p2 = tf.add_paragraph()
        p2.text = f'"{msg}"'
        p2.font.name = "Arial"
        p2.font.size = Pt(11)
        p2.font.color.rgb = C_TEXT_WHITE
        p2.space_after = Pt(6)

    # ==========================================
    # SLIDE 8: EMPIRICAL BENCHMARKS & HARDWARE METRICS
    # ==========================================
    s8 = prs.slides.add_slide(blank_layout)
    apply_bg(s8)
    add_header(s8, "Empirical Benchmark Performance: Sub-Second Latency at the Edge", "HARDWARE & PERFORMANCE METRICS")

    # Metrics Grid (4 KPI Cards)
    kpis = [
        ("4.55 ms", "PERCEPTION LATENCY", "YOLO11s + ByteTrack Object Tracking", C_CYAN),
        ("0.30 ms", "RULE ENGINE SPEED", "Loitering, Aspect Ratio & Tripwires", C_EMERALD),
        ("28.4 FPS", "SUSTAINED STREAM FPS", "Real-Time 1080p Video Ingestion", C_HIGHLIGHT),
        ("< 3.2 GB", "PEAK VRAM USAGE", "Consumer Laptop & Apple Silicon MPS", C_INDIGO)
    ]
    kpi_w = Inches(2.7)
    kpi_gap = Inches(0.31)
    for idx, (val, title, sub, col) in enumerate(kpis):
        left_p = Inches(0.8) + idx * (kpi_w + kpi_gap)
        card = add_card(s8, left_p, Inches(1.8), kpi_w, Inches(1.9), "", "", C_CARD, col)
        tf = card.text_frame
        p_val = tf.paragraphs[0]
        p_val.text = val
        p_val.font.name = "Arial"
        p_val.font.size = Pt(36)
        p_val.font.bold = True
        p_val.font.color.rgb = col
        p_val.alignment = PP_ALIGN.CENTER
        
        p_t = tf.add_paragraph()
        p_t.text = title
        p_t.font.name = "Arial"
        p_t.font.size = Pt(11)
        p_t.font.bold = True
        p_t.font.color.rgb = C_TEXT_WHITE
        p_t.alignment = PP_ALIGN.CENTER
        p_t.space_before = Pt(4)

        p_s = tf.add_paragraph()
        p_s.text = sub
        p_s.font.name = "Arial"
        p_s.font.size = Pt(9)
        p_s.font.color.rgb = C_TEXT_MUTED
        p_s.alignment = PP_ALIGN.CENTER

    # Benchmark Summary Table
    c_table = add_card(s8, Inches(0.8), Inches(4.0), Inches(11.733), Inches(2.7), "Comprehensive Component Latency & Accuracy Breakdown", "Measured across UCF-Crime & SCVD Benchmark Suites")
    tf = c_table.text_frame
    bench_rows = [
        "• Tier 1 Perception (YOLO11n + ByteTrack): 4.55 ms median | 99.4% detection recall on human targets",
        "• Tier 2 Spatio-Temporal Rule Engine: 0.30 ms median | Zero false alarms on horizontal aspect ratios (person down)",
        "• Tier 3 MobileNetV3 Threat Classifier: 8.20 ms median | 99.91% training accuracy, 87.32% validation accuracy",
        "• Chatbot Tool RAG Query Response: 35.01 ms median | LanceDB vector search + SQLite temporal filters",
        "• Cascade Early-Exit Filter Efficiency: 98.0% of frames exit early, avoiding unnecessary compute cycles"
    ]
    for r in bench_rows:
        p = tf.add_paragraph()
        p.text = r
        p.font.name = "Arial"
        p.font.size = Pt(11)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(4)

    # ==========================================
    # SLIDE 9: USER EXPERIENCE & DESIGN
    # ==========================================
    s9 = prs.slides.add_slide(blank_layout)
    apply_bg(s9)
    add_header(s9, "Modern Google Stitch Cybernetic Interface & Aurora Canvas", "USER EXPERIENCE & UI DESIGN")

    c_ui1 = add_card(s9, Inches(0.8), Inches(1.8), Inches(3.64), Inches(4.9), "1. Dynamic Aurora Borealis", "Living visual intelligence atmosphere")
    tf = c_ui1.text_frame
    u_pts = [
        "Dual-wave Perlin noise simulation rendered on HTML5 2D canvas.",
        "Interactive cursor magnetic ripple effects that respond dynamically to mouse movement.",
        "Atmospheric emerald and cyan chromatic glow creates a high-tech mission control aesthetic.",
        "Zero performance penalty (under 1% GPU overhead via requestAnimationFrame)."
    ]
    for pt in u_pts:
        p = tf.add_paragraph()
        p.text = "✦ " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    c_ui2 = add_card(s9, Inches(4.84), Inches(1.8), Inches(3.64), Inches(4.9), "2. Floating Workstation", "Professional security console")
    tf = c_ui2.text_frame
    u_pts2 = [
        "Floating glassmorphic video card with ambient edge glow.",
        "Real-time synchronized canvas overlay rendering colored bounding boxes and confidence badges.",
        "Workstation controls island for toggling Bounding Boxes and Low-Light CLAHE filters.",
        "Visual pulsing ingestion spinner for real-time neural transcoding feedback."
    ]
    for pt in u_pts2:
        p = tf.add_paragraph()
        p.text = "✦ " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    c_ui3 = add_card(s9, Inches(8.88), Inches(1.8), Inches(3.64), Inches(4.9), "3. Ocula Identity & Tab Favicon", "Unified brand system")
    tf = c_ui3.text_frame
    u_pts3 = [
        "Ocula Ouroboros shield logo with luminous cyan gradient.",
        "Cohesive favicon and web page title branding in browser tabs.",
        "Google Stitch search bar with quick suggestion cards for one-click security audits.",
        "Collapsible System Intelligence drawer for streamlined operator focus."
    ]
    for pt in u_pts3:
        p = tf.add_paragraph()
        p.text = "✦ " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    # ==========================================
    # SLIDE 10: REAL-WORLD IMPACT & USE CASES
    # ==========================================
    s10 = prs.slides.add_slide(blank_layout)
    apply_bg(s10)
    add_header(s10, "Deployment Verticals: Commercial, Municipal & Critical Facilities", "REAL-WORLD APPLICATIONS")

    apps = [
        ("Smart Cities & Transit", "Monitors subways, bus depots, and public squares for physical fighting, crowd panics, and unattended bags.", C_CYAN),
        ("Commercial Logistics", "Protects loading docks and warehouses against unauthorized nighttime breach, vehicle tailgating, and package theft.", C_EMERALD),
        ("Healthcare & Elder Care", "Detects slip-and-fall events (person down) immediately with zero cameras leaving the premises, ensuring 100% HIPAA privacy.", C_HIGHLIGHT),
        ("Critical Infrastructure", "Guards electrical substations, water utilities, and perimeter fences with tripwires and instant forensic alert dispatches.", C_INDIGO),
    ]

    card_w = Inches(5.6)
    card_h = Inches(2.3)
    positions = [
        (Inches(0.8), Inches(1.8)),
        (Inches(6.8), Inches(1.8)),
        (Inches(0.8), Inches(4.4)),
        (Inches(6.8), Inches(4.4))
    ]

    for (title, desc, col), (x, y) in zip(apps, positions):
        card = add_card(s10, x, y, card_w, card_h, title, "", C_CARD, col)
        tf = card.text_frame
        p = tf.add_paragraph()
        p.text = desc
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_before = Pt(4)

    # ==========================================
    # SLIDE 11: FUTURE ROADMAP & CONCLUSION
    # ==========================================
    s11 = prs.slides.add_slide(blank_layout)
    apply_bg(s11)
    add_header(s11, "Future Roadmap: Distributed Multi-Camera Re-ID & Edge Hardware", "LOOKING FORWARD")

    c_road = add_card(s11, Inches(0.8), Inches(1.8), Inches(5.6), Inches(4.9), "Future Technology Roadmap", "Next development phases")
    tf = c_road.text_frame
    r_pts = [
        ("Cross-Camera Re-ID", "Track suspected individuals across dozens of disconnected cameras without facial recognition."),
        ("Edge Hardware Appliance", "Pre-packaged deployment on NVIDIA Jetson Orin Nano ($249) and Raspberry Pi 5 with Hailo-8 NPU."),
        ("Audio Threat Sensing", "Multi-modal acoustic integration for gunshots, breaking glass, and distress screams."),
        ("Autonomous Drone Ingestion", "Aerial surveillance stream ingestion with GPS coordinate geo-tagging.")
    ]
    for h, b in r_pts:
        p = tf.add_paragraph()
        p.text = f"🚀 {h}: "
        p.font.name = "Arial"
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_CYAN
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(8)

    c_concl = add_card(s11, Inches(6.8), Inches(1.8), Inches(5.733), Inches(4.9), "Conclusion: Edge AI That Protects", "Summary of project achievement")
    tf2 = c_concl.text_frame
    c_pts = [
        "Ocula solves the fundamental crisis in modern video surveillance: converting overwhelming raw feeds into immediate, actionable intelligence.",
        "By enforcing 100% edge processing, enterprise privacy is mathematically guaranteed with zero external cloud dependencies.",
        "The 5-tier early exit cascade achieves 28.4 FPS on consumer hardware with 87.3% threat detection accuracy.",
        "Complete open-source implementation: ready to clone, deploy, and scale."
    ]
    for pt in c_pts:
        p = tf2.add_paragraph()
        p.text = "✓ " + pt
        p.font.name = "Arial"
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_WHITE
        p.space_after = Pt(10)

    # ==========================================
    # SLIDE 12: THANK YOU / Q&A
    # ==========================================
    s12 = prs.slides.add_slide(blank_layout)
    apply_bg(s12)

    # Ambient Accent Glow
    glow2 = s12.shapes.add_shape(MSO_SHAPE.OVAL, Inches(4.5), Inches(1.2), Inches(4.33), Inches(4.5))
    glow2.fill.solid()
    glow2.fill.fore_color.rgb = RGBColor(14, 30, 58)
    glow2.line.fill.background()

    if logo_path.exists():
        s12.shapes.add_picture(str(logo_path), Inches(5.4), Inches(1.5), width=Inches(2.5), height=Inches(2.5))

    t_box = s12.shapes.add_textbox(Inches(1.5), Inches(4.3), Inches(10.333), Inches(2.5))
    tf12 = t_box.text_frame
    tf12.word_wrap = True

    p_ty = tf12.paragraphs[0]
    p_ty.text = "THANK YOU"
    p_ty.font.name = "Arial"
    p_ty.font.size = Pt(44)
    p_ty.font.bold = True
    p_ty.font.color.rgb = C_TEXT_WHITE
    p_ty.alignment = PP_ALIGN.CENTER

    p_qa = tf12.add_paragraph()
    p_qa.text = "Questions & Demonstration"
    p_qa.font.name = "Arial"
    p_qa.font.size = Pt(20)
    p_qa.font.bold = True
    p_qa.font.color.rgb = C_CYAN
    p_qa.alignment = PP_ALIGN.CENTER
    p_qa.space_before = Pt(8)
    p_qa.space_after = Pt(12)

    p_repo = tf12.add_paragraph()
    p_repo.text = "GitHub Repository: https://github.com/Adhyayan-Dimri/Ocula.git"
    p_repo.font.name = "Arial"
    p_repo.font.size = Pt(13)
    p_repo.font.color.rgb = C_EMERALD
    p_repo.alignment = PP_ALIGN.CENTER

    out_path = base_dir / "Ocula_Project_Presentation.pptx"
    prs.save(str(out_path))
    print(f"Presentation successfully created at: {out_path}")
    return str(out_path)

if __name__ == "__main__":
    build_presentation()
