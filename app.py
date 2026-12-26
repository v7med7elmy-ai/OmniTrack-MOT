import sys
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import yaml

# Ensure src is importable even if not installed in editable mode
ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from omitrack.tracker import PRESETS, build_tracker
from omitrack.visualize import draw_tracks

# ==========================================
# 1. PAGE CONFIG & LUXURY ANIMATED CSS
# ==========================================
st.set_page_config(
    page_title="OmniTrack-MOT | AI Tracking Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
    --bg-dark: #050811;
    --glass-bg: rgba(15, 23, 42, 0.55);
    --glass-border: rgba(56, 189, 248, 0.22);
    --cyan: #00D4FF;
    --violet: #8B5CF6;
    --emerald: #10B981;
    --amber: #F59E0B;
}

/* Main Animated Background */
.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(0, 212, 255, 0.14), transparent 36%),
        radial-gradient(circle at 88% 12%, rgba(139, 92, 246, 0.16), transparent 38%),
        radial-gradient(circle at 50% 90%, rgba(16, 185, 129, 0.10), transparent 40%),
        linear-gradient(135deg, #050811 0%, #0A1020 50%, #060913 100%);
    font-family: 'Space Grotesk', sans-serif;
    color: #E2E8F0;
}

/* Subtle Animated Grid Overlay */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.03) 1px, transparent 1px);
    background-size: 42px 42px;
    pointer-events: none;
    z-index: 0;
}

/* Sidebar Glass Styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 13, 27, 0.92) 0%, rgba(12, 19, 36, 0.96) 100%);
    border-right: 1px solid rgba(0, 212, 255, 0.18);
    backdrop-filter: blur(18px);
}

/* Animations */
@keyframes gradientFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); transform: scale(1); }
    50% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); transform: scale(1.15); }
}

@keyframes floatIn {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes scanline {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(200%); }
}

/* Hero Banner */
.hero-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(125deg, rgba(15, 23, 42, 0.82), rgba(19, 30, 58, 0.68));
    border: 1px solid rgba(0, 212, 255, 0.28);
    border-radius: 22px;
    padding: 28px 34px;
    margin-bottom: 22px;
    backdrop-filter: blur(20px);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    animation: floatIn 0.6s ease-out;
}

.hero-card::after {
    content: "";
    position: absolute;
    top: 0; left: 0;
    width: 45%; height: 2px;
    background: linear-gradient(90deg, transparent, #00D4FF, #8B5CF6, transparent);
    animation: scanline 4.5s linear infinite;
}

.hero-title {
    font-size: 2.5rem;
    font-weight: 700;
    margin: 6px 0 4px 0;
    background: linear-gradient(90deg, #FFFFFF, #00D4FF, #A78BFA, #00D4FF);
    background-size: 250% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientFlow 5s ease infinite;
    letter-spacing: -0.5px;
}

.hero-sub {
    color: #94A3B8;
    font-size: 1.02rem;
    margin: 0;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 14px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.38);
    color: #34D399;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.8px;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    animation: pulseGlow 1.8s infinite;
}

/* KPI Glass Cards */
.kpi-card {
    background: rgba(15, 23, 42, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 18px;
    padding: 18px 20px;
    backdrop-filter: blur(14px);
    transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1);
    position: relative;
    overflow: hidden;
    animation: floatIn 0.5s ease-out;
}

.kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(0, 212, 255, 0.55);
    box-shadow: 0 12px 32px rgba(0, 212, 255, 0.15);
}

.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: #94A3B8;
    font-family: 'JetBrains Mono', monospace;
}

.kpi-value {
    font-size: 1.95rem;
    font-weight: 700;
    margin-top: 6px;
    font-family: 'JetBrains Mono', monospace;
    color: #F8FAFC;
}

.kpi-accent-cyan { border-top: 3px solid #00D4FF; }
.kpi-accent-violet { border-top: 3px solid #8B5CF6; }
.kpi-accent-emerald { border-top: 3px solid #10B981; }
.kpi-accent-amber { border-top: 3px solid #F59E0B; }

/* Mode Feature Cards */
.glass-panel {
    background: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 18px;
    padding: 20px 22px;
    backdrop-filter: blur(16px);
    transition: all 0.25s ease;
    height: 100%;
}

.glass-panel:hover {
    border-color: rgba(139, 92, 246, 0.55);
    box-shadow: 0 10px 30px rgba(139, 92, 246, 0.12);
}

/* Neon Buttons */
.stButton > button {
    background: linear-gradient(90deg, #0284C7, #7C3AED);
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.55rem 1.2rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px;
    transition: all 0.25s ease !important;
    box-shadow: 0 6px 20px rgba(2, 132, 199, 0.32);
}

.stButton > button:hover {
    transform: translateY(-2px) scale(1.01);
    box-shadow: 0 10px 28px rgba(124, 58, 237, 0.45);
}

/* Styled Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: rgba(15, 23, 42, 0.55);
    padding: 6px;
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.16);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 12px;
    padding: 10px 20px;
    color: #94A3B8;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, rgba(0, 212, 255, 0.2), rgba(139, 92, 246, 0.25)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(0, 212, 255, 0.4) !important;
}

/* Animated Progress Bars for Benchmarks */
.bar-wrap {
    margin: 10px 0;
}
.bar-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.88rem;
    margin-bottom: 4px;
    font-family: 'JetBrains Mono', monospace;
}
.bar-track {
    width: 100%;
    height: 10px;
    background: rgba(30, 41, 59, 0.9);
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #00D4FF, #8B5CF6);
    box-shadow: 0 0 12px rgba(0, 212, 255, 0.55);
}

/* Video Viewport Frame */
.video-frame-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 16px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(0, 212, 255, 0.28);
    border-bottom: none;
    border-radius: 16px 16px 0 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #38BDF8;
}

/* Hide Streamlit Branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================
# 2. HELPERS & CACHING
# ==========================================
def load_default_config():
    cfg_path = ROOT / "configs" / "tracker_config.yaml"
    defaults = {
        "iou_thresh": 0.3,
        "max_age": 30,
        "min_hits": 3,
        "appearance_weight": 0.5,
        "feature_momentum": 0.1,
    }
    if cfg_path.is_file():
        loaded = yaml.safe_load(cfg_path.read_text()) or {}
        defaults.update(loaded)
    return defaults


@st.cache_resource(show_spinner="Loading YOLOv8 Neural Detector...")
def load_yolo_model(model_path: str):
    from ultralytics import YOLO
    return YOLO(model_path)


def kpi_html(label: str, value: str, accent: str = "cyan") -> str:
    return f"""
    <div class="kpi-card kpi-accent-{accent}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
    </div>
    """


def benchmark_bar(label: str, pct: float, color_grad: str = "linear-gradient(90deg, #00D4FF, #8B5CF6)"):
    return f"""
    <div class="bar-wrap">
        <div class="bar-header">
            <span>{label}</span>
            <span style="color:#00D4FF; font-weight:700;">{pct:.2f}%</span>
        </div>
        <div class="bar-track">
            <div class="bar-fill" style="width:{min(pct, 100)}%; background:{color_grad};"></div>
        </div>
    </div>
    """


# ==========================================
# 3. HERO HEADER
# ==========================================
st.markdown(
    """
    <div class="hero-card">
        <div class="status-pill">
            <span class="status-dot"></span>
            OMNITRACK-MOT ENGINE • READY
        </div>
        <div class="hero-title">OmniTrack-MOT Studio</div>
        <p class="hero-sub">
            Modular Multi-Object Tracking Command Center — Kalman Motion • Gated Hungarian Assignment • CLAHE + Two-Part HSV Re-ID
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 4. SIDEBAR COMMAND CENTER
# ==========================================
defaults = load_default_config()

with st.sidebar:
    st.markdown("### ⚡ Tracker Control Deck")
    mode = st.selectbox(
        "Tracking Mode",
        options=["full", "hungarian", "kalman", "basic"],
        index=0,
        help="Switch between the 4 modular tracking pipelines.",
    )

    mode_badges = {
        "basic": "IoU + Greedy Matching",
        "kalman": "Kalman Prediction + Greedy",
        "hungarian": "Kalman + Gated Hungarian",
        "full": "Kalman + Hungarian + HSV Appearance",
    }
    st.info(f"**Active Pipeline:** {mode_badges[mode]}")

    st.markdown("---")
    st.markdown("### 🎛️ Hyperparameters")
    iou_thresh = st.slider("IoU Gate Threshold", 0.05, 0.90, float(defaults["iou_thresh"]), 0.05)
    max_age = st.slider("Max Age (Frames)", 1, 90, int(defaults["max_age"]), 1)
    min_hits = st.slider("Min Hits to Confirm", 1, 10, int(defaults["min_hits"]), 1)

    is_full = mode == "full"
    appearance_weight = st.slider(
        "Appearance Weight (Full Mode)",
        0.0, 1.0, float(defaults["appearance_weight"]), 0.05,
        disabled=not is_full,
    )
    feature_momentum = st.slider(
        "Feature EMA Momentum",
        0.0, 1.0, float(defaults["feature_momentum"]), 0.05,
        disabled=not is_full,
    )

    st.markdown("---")
    st.markdown("### 🤖 YOLO Detector")
    model_path = st.text_input("Model Weights", value="yolov8n.pt")
    conf_thresh = st.slider("Detection Confidence", 0.10, 0.95, 0.50, 0.05)


# ==========================================
# 5. MAIN NAVIGATION TABS
# ==========================================
tab_live, tab_bench, tab_arch = st.tabs([
    "🎥 Live AI Tracking Studio",
    "📊 MOT17 Benchmarks & Report",
    "🧠 System Architecture",
])


# ------------------------------------------
# TAB 1: LIVE AI TRACKING STUDIO
# ------------------------------------------
with tab_live:
    src_col1, src_col2, src_col3 = st.columns([2, 2, 1.2])
    with src_col1:
        source_type = st.radio(
            "Input Stream",
            ["📷 Live Webcam", "📁 Upload Video", "🎬 Project Demo Video"],
            horizontal=True,
        )

    video_source = None
    temp_file_path = None

    with src_col2:
        if source_type == "📷 Live Webcam":
            cam_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
            video_source = int(cam_index)
        elif source_type == "📁 Upload Video":
            uploaded = st.file_uploader("Drop MP4 / AVI / MOV", type=["mp4", "avi", "mov"])
            if uploaded is not None:
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded.read())
                temp_file_path = tfile.name
                video_source = temp_file_path
        else:
            demo_path = ROOT / "outputs" / "live_demo_02.mp4"
            if demo_path.is_file():
                st.success(f"Loaded: `{demo_path.name}`")
                video_source = str(demo_path)
            else:
                st.warning("`outputs/live_demo_02.mp4` not found.")

    with src_col3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run_stream = st.toggle("🚀 START ENGINE", value=False)

    # Live Telemetry KPIs
    k1, k2, k3, k4 = st.columns(4)
    kpi_fps = k1.empty()
    kpi_active = k2.empty()
    kpi_lost = k3.empty()
    kpi_total = k4.empty()

    kpi_fps.markdown(kpi_html("Inference Speed", "0.0 FPS", "cyan"), unsafe_allow_html=True)
    kpi_active.markdown(kpi_html("Active Tracks", "0", "emerald"), unsafe_allow_html=True)
    kpi_lost.markdown(kpi_html("Occluded / Lost", "0", "amber"), unsafe_allow_html=True)
    kpi_total.markdown(kpi_html("Unique IDs Seen", "0", "violet"), unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Video Viewport
    st.markdown(
        f"""
        <div class="video-frame-header">
            <span>● LIVE VIEWPORT // MODE: {mode.upper()}</span>
            <span>IOU≥{iou_thresh:.2f} | MAX_AGE={max_age} | MIN_HITS={min_hits}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    frame_placeholder = st.empty()

    if run_stream:
        if video_source is None:
            st.warning("Please select or upload a valid video source first.")
        else:
            try:
                model = load_yolo_model(model_path)
                tracker = build_tracker(
                    mode=mode,
                    iou_thresh=iou_thresh,
                    max_age=max_age,
                    min_hits=min_hits,
                    appearance_weight=appearance_weight,
                    feature_momentum=feature_momentum,
                )
                cap = cv2.VideoCapture(video_source)
                if not cap.isOpened():
                    st.error(f"Could not open video source: {video_source}")
                else:
                    trails = defaultdict(lambda: deque(maxlen=30))
                    seen_ids = set()
                    while run_stream and cap.isOpened():
                        ok, frame = cap.read()
                        if not ok:
                            break
                        t0 = time.perf_counter()
                        result = model.predict(frame, classes=[0], conf=conf_thresh, verbose=False)[0]
                        boxes = result.boxes
                        if boxes is not None and len(boxes) > 0:
                            detections = np.column_stack(
                                (boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())
                            )
                        else:
                            detections = np.empty((0, 5), dtype=np.float64)

                        tracks = tracker.update(detections, frame)
                        lost = tracker.lost_tracks()
                        for trk in tracks:
                            seen_ids.add(int(trk[4]))

                        canvas = draw_tracks(
                            frame,
                            tracks,
                            trails,
                            tracker.predicted_boxes(),
                            tracker.reappeared_ids,
                            lost,
                        )
                        fps = 1.0 / max(time.perf_counter() - t0, 1e-9)

                        # Update Telemetry
                        kpi_fps.markdown(kpi_html("Inference Speed", f"{fps:.1f} FPS", "cyan"), unsafe_allow_html=True)
                        kpi_active.markdown(kpi_html("Active Tracks", str(len(tracks)), "emerald"), unsafe_allow_html=True)
                        kpi_lost.markdown(kpi_html("Occluded / Lost", str(len(lost)), "amber"), unsafe_allow_html=True)
                        kpi_total.markdown(kpi_html("Unique IDs Seen", str(len(seen_ids)), "violet"), unsafe_allow_html=True)

                        rgb_frame = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                    cap.release()
            except Exception as exc:
                st.error(f"Engine Error: {exc}")
    else:
        frame_placeholder.markdown(
            """
            <div style="
                height: 360px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                background: rgba(7, 11, 22, 0.78);
                border: 1px solid rgba(0, 212, 255, 0.25);
                border-radius: 0 0 18px 18px;
                color: #64748B;
            ">
                <div style="font-size: 3rem; margin-bottom: 10px;">🎯</div>
                <div style="font-size: 1.1rem; color: #CBD5E1; font-weight: 600;">Engine Standby</div>
                <div style="font-size: 0.9rem; margin-top: 4px;">Toggle <b>🚀 START ENGINE</b> above to begin real-time multi-object tracking</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------
# TAB 2: MOT17 BENCHMARKS & REPORT
# ------------------------------------------
with tab_bench:
    b1, b2 = st.columns(2)
    with b1:
        st.markdown(
            f"""
            <div class="glass-panel">
                <h4 style="margin-top:0; color:#F8FAFC;">🏆 MOT17 Detector Families (Hungarian)</h4>
                <p style="color:#94A3B8; font-size:0.88rem;">Evaluated across 7 MOT17 training sequences via TrackEval (MOTA)</p>
                {benchmark_bar("SDP  — MOTA (IDF1: 62.21% | HOTA: 51.58%)", 63.05, "linear-gradient(90deg, #10B981, #00D4FF)")}
                {benchmark_bar("FRCNN — MOTA (IDF1: 53.66% | HOTA: 46.94%)", 48.68, "linear-gradient(90deg, #00D4FF, #8B5CF6)")}
                {benchmark_bar("DPM  — MOTA (IDF1: 33.33% | HOTA: 27.54%)", 20.50, "linear-gradient(90deg, #F59E0B, #EF4444)")}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with b2:
        st.markdown(
            f"""
            <div class="glass-panel">
                <h4 style="margin-top:0; color:#F8FAFC;">🔬 4-Mode Ablation (MOT17-02-FRCNN)</h4>
                <p style="color:#94A3B8; font-size:0.88rem;">IDF1 Identity Preservation Score Comparison</p>
                {benchmark_bar("Basic     (MOTA: 32.30% | HOTA: 35.26%)", 40.25)}
                {benchmark_bar("Kalman    (MOTA: 32.28% | HOTA: 35.20%)", 39.92)}
                {benchmark_bar("Full      (MOTA: 32.29% | HOTA: 35.01%)", 39.87)}
                {benchmark_bar("Hungarian (MOTA: 32.13% | HOTA: 34.95%)", 39.61)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # Display Saved Report Figures
    ablation_img = ROOT / "report" / "ablation.png"
    sweeps_img = ROOT / "report" / "parameter_sweeps.png"
    img_c1, img_c2 = st.columns(2)
    with img_c1:
        if ablation_img.is_file():
            st.markdown("##### 📈 Mode Ablation Study")
            st.image(str(ablation_img), use_container_width=True)
    with img_c2:
        if sweeps_img.is_file():
            st.markdown("##### 🎚️ Parameter Sweeps")
            st.image(str(sweeps_img), use_container_width=True)

    # Diagnostic Sample Frames
    s1 = ROOT / "outputs" / "visualization" / "samples" / "success_000004.jpg"
    s2 = ROOT / "outputs" / "visualization" / "samples" / "id_switch_000145.jpg"
    if s1.is_file() or s2.is_file():
        st.markdown("##### 🖼️ Diagnostic Frame Samples")
        sc1, sc2 = st.columns(2)
        if s1.is_file():
            sc1.image(str(s1), caption="Stable Tracking — Frame 000004", use_container_width=True)
        if s2.is_file():
            sc2.image(str(s2), caption="ID Switch Diagnostic — Frame 000145", use_container_width=True)


# ------------------------------------------
# TAB 3: ARCHITECTURE & LIVE COST FORMULA
# ------------------------------------------
with tab_arch:
    st.markdown(
        """
        <div class="glass-panel" style="margin-bottom: 18px;">
            <h4 style="margin-top:0; color:#00D4FF;">⚙️ Modular Tracking-by-Detection Architecture</h4>
            <p style="color:#CBD5E1;">
                Every frame passes through <b>Detection → Motion Prediction (Kalman) → Gated Cost Matrix → One-to-One Assignment (Hungarian / Greedy) → Track Lifecycle Management</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("1. Motion Model", "kalman.py", "Constant-velocity Kalman Filter predicting bounding box trajectory across occlusions.", "#00D4FF"),
        ("2. Association", "association.py", "Vectorized IoU matrix with IoU gating + SciPy Hungarian optimal linear assignment.", "#8B5CF6"),
        ("3. Appearance", "appearance.py", "CLAHE lighting normalization + Two-part (upper/lower) HSV color histograms with Bhattacharyya distance.", "#10B981"),
        ("4. Core Lifecycle", "tracker.py", "Manages tentative vs confirmed tracks (min_hits), occlusion buffer (max_age), and persistent IDs.", "#F59E0B"),
    ]
    for col, (title, fname, desc, color) in zip([c1, c2, c3, c4], cards):
        col.markdown(
            f"""
            <div class="glass-panel" style="border-top: 3px solid {color};">
                <div style="font-family:'JetBrains Mono'; font-size:0.75rem; color:{color};">{fname}</div>
                <h5 style="margin:6px 0 8px 0; color:#F8FAFC;">{title}</h5>
                <p style="font-size:0.86rem; color:#94A3B8; margin:0;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.markdown("#### 🧮 Live Active Cost Function")
    if mode == "full":
        st.latex(
            rf"\text{{Cost}}(i, j) = {(1 - appearance_weight):.2f} \cdot (1 - \text{{IoU}}_{{ij}}) + {appearance_weight:.2f} \cdot d_{{\text{{Bhattacharyya}}}}(i, j) \quad \text{{subject to }} \text{{IoU}}_{{ij}} \ge {iou_thresh:.2f}"
        )
    else:
        st.latex(
            rf"\text{{Cost}}(i, j) = 1 - \text{{IoU}}_{{ij}} \quad \text{{subject to }} \text{{IoU}}_{{ij}} \ge {iou_thresh:.2f}"
        )