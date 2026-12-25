"""
QuickPick AI - Desktop Dashboard
Real-time fruit & vegetable inspection, quality grading, pricing and virtual sorting.
"""

import os
import warnings

# Suppress HuggingFace unauthenticated request warnings
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import cv2
import time
import streamlit as st

from quickpick_engine import process_frame


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="QuickPick AI",
    page_icon="🥦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS - PROFESSIONAL DARK THEME
# ============================================================

st.markdown("""
<style>
/* ---------- Global ---------- */
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

/* ---------- Background ---------- */
.stApp {
    background: linear-gradient(135deg, #0f1117 0%, #1a1d2e 50%, #0f1117 100%);
    color: #e0e0e0;
}

/* ---------- Main header ---------- */
.qp-header {
    background: linear-gradient(90deg, #00c853, #00897b, #0288d1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.8rem;
    font-weight: 900;
    letter-spacing: 1px;
    margin-bottom: 0;
}

.qp-subheader {
    color: #78909c;
    font-size: 1.0rem;
    margin-top: -4px;
    margin-bottom: 12px;
}

/* ---------- Metric cards ---------- */
[data-testid="metric-container"] {
    background: linear-gradient(145deg, #1e2130, #252840);
    border: 1px solid #2d3250;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}

[data-testid="metric-container"] label {
    color: #90caf9 !important;
    font-size: 0.78rem !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 1.6rem !important;
    font-weight: 700;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12151f 0%, #1a1d2e 100%) !important;
    border-right: 1px solid #2d3250;
}

[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2 {
    color: #00c853 !important;
}

/* ---------- Slider ---------- */
[data-testid="stSlider"] > div > div > div {
    background: linear-gradient(90deg, #00c853, #0288d1) !important;
}

/* ---------- Status / Alert boxes ---------- */
.stAlert {
    border-radius: 12px !important;
    border: none !important;
}

.stAlert[data-baseweb="notification"] {
    font-size: 0.95rem;
}

/* ---------- Divider ---------- */
hr {
    border-top: 1px solid #2d3250 !important;
    margin: 12px 0 !important;
}

/* ---------- Bin Cards ---------- */
.bin-card {
    border-radius: 14px;
    padding: 18px 14px;
    text-align: center;
    font-weight: 700;
    font-size: 1.0rem;
    letter-spacing: 0.04em;
    margin-bottom: 6px;
    transition: all 0.3s ease;
}

.bin-a {
    background: linear-gradient(145deg, #0a2818, #0d3320);
    border: 2px solid #00c853;
    color: #00c853;
    box-shadow: 0 0 18px rgba(0,200,83,0.15);
}

.bin-a-active {
    background: linear-gradient(145deg, #0d4020, #1b5e20);
    border: 2px solid #00e676;
    color: #ffffff;
    box-shadow: 0 0 28px rgba(0,230,118,0.45);
    animation: pulse-green 1.5s infinite;
}

.bin-b {
    background: linear-gradient(145deg, #1a1a0a, #252510);
    border: 2px solid #ffd600;
    color: #ffd600;
    box-shadow: 0 0 18px rgba(255,214,0,0.10);
}

.bin-b-active {
    background: linear-gradient(145deg, #2e2900, #3e3700);
    border: 2px solid #ffea00;
    color: #ffffff;
    box-shadow: 0 0 28px rgba(255,234,0,0.45);
    animation: pulse-yellow 1.5s infinite;
}

.bin-c {
    background: linear-gradient(145deg, #1a0a0a, #250d0d);
    border: 2px solid #ff5252;
    color: #ff5252;
    box-shadow: 0 0 18px rgba(255,82,82,0.10);
}

.bin-c-active {
    background: linear-gradient(145deg, #3e0000, #5c0000);
    border: 2px solid #ff1744;
    color: #ffffff;
    box-shadow: 0 0 28px rgba(255,23,68,0.45);
    animation: pulse-red 1.5s infinite;
}

@keyframes pulse-green {
    0%,100% { box-shadow: 0 0 20px rgba(0,230,118,0.4); }
    50%      { box-shadow: 0 0 40px rgba(0,230,118,0.8); }
}
@keyframes pulse-yellow {
    0%,100% { box-shadow: 0 0 20px rgba(255,234,0,0.4); }
    50%      { box-shadow: 0 0 40px rgba(255,234,0,0.8); }
}
@keyframes pulse-red {
    0%,100% { box-shadow: 0 0 20px rgba(255,23,68,0.4); }
    50%      { box-shadow: 0 0 40px rgba(255,23,68,0.8); }
}

/* ---------- Info table rows ---------- */
.info-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid #2d3250;
    font-size: 0.9rem;
}
.info-label { color: #78909c; font-weight: 600; }
.info-value { color: #e0e0e0; font-weight: 500; text-align: right; }

/* ---------- Detection history ---------- */
.hist-row {
    background: #1e2130;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.82rem;
    border-left: 3px solid #00c853;
}
.hist-row-b { border-left-color: #ffd600; }
.hist-row-c { border-left-color: #ff5252; }

/* ---------- Section headers ---------- */
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #90caf9;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 10px;
    padding-bottom: 6px;
    border-bottom: 2px solid #2d3250;
}

/* ---------- Camera container ---------- */
.camera-container {
    border-radius: 16px;
    overflow: hidden;
    border: 2px solid #2d3250;
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
}

/* ---------- Badge ---------- */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    margin-left: 6px;
}
.badge-green  { background: #0d3320; color: #00e676; border: 1px solid #00c853; }
.badge-yellow { background: #2e2900; color: #ffea00; border: 1px solid #ffd600; }
.badge-red    { background: #3e0000; color: #ff5252; border: 1px solid #ff1744; }

/* ---------- Streamlit image ---------- */
[data-testid="stImage"] img {
    border-radius: 14px;
}

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0f1117; }
::-webkit-scrollbar-thumb { background: #2d3250; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DEFAULTS
# ============================================================

DEFAULT_HOLD_SECONDS = 3.0
DEFAULT_MIN_CONF     = 0.50
FRAME_DELAY          = 0.03
MAX_HISTORY          = 8


# ============================================================
# SESSION STATE - Detection history
# ============================================================

if "detection_history" not in st.session_state:
    st.session_state.detection_history = []


# ============================================================
# HEADER
# ============================================================

col_logo, col_title = st.columns([1, 11])
with col_logo:
    st.markdown("<div style='font-size:3.2rem; margin-top:8px;'>🥦</div>", unsafe_allow_html=True)
with col_title:
    st.markdown('<p class="qp-header">QuickPick AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="qp-subheader">Real-Time Fruit & Vegetable Inspection · Quality Grading · Pricing · Virtual Sorting</p>',
        unsafe_allow_html=True,
    )

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Controls")

    start_camera = st.checkbox("📷 Start Laptop Camera", value=False)
    st.caption(
        "This uses the webcam connected to this PC. To use your phone camera, "
        "run `run_phone_https.bat` and open its HTTPS address on your phone."
    )

    st.markdown("---")

    hold_seconds = st.slider(
        "⏱ Result hold time (s)",
        min_value=1.0, max_value=10.0,
        value=DEFAULT_HOLD_SECONDS, step=0.5
    )

    min_conf = st.slider(
        "🎯 Min confidence threshold",
        min_value=0.10, max_value=0.90,
        value=DEFAULT_MIN_CONF, step=0.05
    )

    st.markdown("---")
    st.markdown("""
**🔬 AI Pipeline:**

🎯 YOLO Detection (40 classes)  
🎨 Colour Analysis  
📏 Size & Shape Analysis  
👁️ Depth Estimation  
🔍 Defect Detection  
🏆 Quality Grading (A / B / C)  
💰 Market Pricing  
📊 Profit Calculation  
📦 Virtual Bin Sorting  
""")

    st.markdown("---")

    if st.button("🗑️ Clear History", width="stretch"):
        st.session_state.detection_history = []

    st.markdown(
        "<div style='color:#455a64;font-size:0.72rem;margin-top:16px;text-align:center;'>"
        "Smart Produce AI v2.0 · GPU Accelerated"
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# LIVE CAMERA FEED + METRIC ROW
# ============================================================

camera_placeholder = st.empty()
camera_placeholder.empty()

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
product_box = m1.empty()
quality_box = m2.empty()
price_box   = m3.empty()
profit_box  = m4.empty()

st.divider()


# ============================================================
# ANALYSIS + SORTING COLUMNS
# ============================================================

left_col, right_col = st.columns([1, 1], gap="medium")

with left_col:
    st.markdown('<div class="section-title">🔍 Live Product Analysis</div>', unsafe_allow_html=True)
    product_info = st.empty()
    quality_info = st.empty()

with right_col:
    st.markdown('<div class="section-title">📦 Virtual Sorting Bins</div>', unsafe_allow_html=True)
    bin_placeholder = st.empty()

st.divider()

# Detection History
st.markdown('<div class="section-title">📋 Recent Detections</div>', unsafe_allow_html=True)
history_placeholder = st.empty()


# ============================================================
# HELPERS
# ============================================================

def grade_badge(grade):
    grade = str(grade).upper()
    if grade == "A":
        return '<span class="badge badge-green">Grade A ★</span>'
    elif grade == "B":
        return '<span class="badge badge-yellow">Grade B</span>'
    else:
        return '<span class="badge badge-red">Grade C</span>'


def render_bins(bin_code):
    bin_code = str(bin_code)
    a_cls = "bin-a-active" if bin_code.startswith("B1") else "bin-a"
    b_cls = "bin-b-active" if bin_code.startswith("B2") else "bin-b"
    c_cls = "bin-c-active" if bin_code.startswith("B3") else "bin-c"

    a_icon = "✅ ACTIVE" if bin_code.startswith("B1") else ""
    b_icon = "✅ ACTIVE" if bin_code.startswith("B2") else ""
    c_icon = "✅ ACTIVE" if bin_code.startswith("B3") else ""

    bin_placeholder.markdown(f"""
<div class="bin-card {a_cls}">
    🏆 B1 — PREMIUM &nbsp;·&nbsp; Grade A<br>
    <span style="font-size:0.82rem;font-weight:400;opacity:0.85;">Highest quality, full market price</span>
    {"<br><span style='font-size:0.78rem;letter-spacing:0.1em;margin-top:4px;display:block;'>⚡ " + a_icon + "</span>" if a_icon else ""}
</div>
<div class="bin-card {b_cls}" style="margin-top:10px;">
    🥈 B2 — STANDARD &nbsp;·&nbsp; Grade B<br>
    <span style="font-size:0.82rem;font-weight:400;opacity:0.85;">Good quality, slight blemishes</span>
    {"<br><span style='font-size:0.78rem;letter-spacing:0.1em;margin-top:4px;display:block;'>⚡ " + b_icon + "</span>" if b_icon else ""}
</div>
<div class="bin-card {c_cls}" style="margin-top:10px;">
    📦 B3 — LOW GRADE &nbsp;·&nbsp; Grade C<br>
    <span style="font-size:0.82rem;font-weight:400;opacity:0.85;">Clearance / processing use</span>
    {"<br><span style='font-size:0.78rem;letter-spacing:0.1em;margin-top:4px;display:block;'>⚡ " + c_icon + "</span>" if c_icon else ""}
</div>
""", unsafe_allow_html=True)


def render_history():
    hist = st.session_state.detection_history
    if not hist:
        history_placeholder.markdown(
            "<div style='color:#455a64;font-size:0.88rem;padding:12px;'>No detections yet. Start the camera and hold produce in view.</div>",
            unsafe_allow_html=True,
        )
        return

    rows_html = ""
    for item in reversed(hist[-MAX_HISTORY:]):
        grade = item.get("quality", "C")
        row_cls = "" if grade == "A" else (" hist-row-b" if grade == "B" else " hist-row-c")
        rows_html += f"""
<div class="hist-row{row_cls}">
  <span><b>{item.get('product','?')}</b> {grade_badge(grade)}</span>
  <span style="color:#78909c;">
    {item.get('colour','?')} · {item.get('size','?')} · {item.get('shape','?')}
  </span>
  <span style="color:#90caf9;">₹{item.get('market_price',0)}</span>
  <span style="color:#78909c;font-size:0.75rem;">{item.get('_time','')}</span>
</div>"""

    history_placeholder.markdown(rows_html, unsafe_allow_html=True)


def show_result(data):
    grade = data.get("quality", "C")
    conf  = data.get("confidence", 0)
    price = data.get("market_price", 0)
    profit = data.get("profit", 0)
    score = data.get("score", 0)

    # Top metrics
    product_box.metric("🛒 Product",      data["product"])
    quality_box.metric("🏆 Quality",      f"Grade {grade}  ({score}/100)")
    price_box.metric("💰 Market Price",   f"₹{price}")
    profit_box.metric("📈 Est. Profit",   f"₹{profit:.1f}")

    # Product info card
    product_info.markdown(f"""
<div style="background:#1e2130;border-radius:14px;padding:16px 18px;border:1px solid #2d3250;">
  <div class="info-row">
    <span class="info-label">🔖 Product</span>
    <span class="info-value"><b>{data.get('product')}</b></span>
  </div>
  <div class="info-row">
    <span class="info-label">🎯 Confidence</span>
    <span class="info-value">{conf:.1%}</span>
  </div>
  <div class="info-row">
    <span class="info-label">🎨 Colour</span>
    <span class="info-value">{data.get('colour','—')}</span>
  </div>
  <div class="info-row">
    <span class="info-label">📐 Size</span>
    <span class="info-value">{data.get('size','—')}</span>
  </div>
  <div class="info-row">
    <span class="info-label">🔷 Shape</span>
    <span class="info-value">{data.get('shape','—')}</span>
  </div>
  <div class="info-row" style="border-bottom:none;">
    <span class="info-label">👁️ Depth Estimate</span>
    <span class="info-value">{data.get('depth',0):.2f}</span>
  </div>
</div>

<div style="background:#1e2130;border-radius:14px;padding:16px 18px;border:1px solid #2d3250;margin-top:10px;">
  <div class="info-row">
    <span class="info-label">🏅 Quality Grade</span>
    <span class="info-value">{grade_badge(grade)}</span>
  </div>
  <div class="info-row">
    <span class="info-label">📊 Quality Score</span>
    <span class="info-value">{score}/100</span>
  </div>
  <div class="info-row">
    <span class="info-label">🔍 Defect Level</span>
    <span class="info-value">{data.get('defect','—')}</span>
  </div>
  <div class="info-row" style="border-bottom:none;">
    <span class="info-label">📉 Defect %</span>
    <span class="info-value">{data.get('defect_percentage',0):.1f}%</span>
  </div>
</div>
""", unsafe_allow_html=True)

    quality_info.empty()
    render_bins(data.get("bin", ""))


def show_waiting(message="Click **'📷 Start Laptop Camera'** in the sidebar to begin."):
    product_box.metric("🛒 Product",    "—")
    quality_box.metric("🏆 Quality",    "—")
    price_box.metric("💰 Market Price", "—")
    profit_box.metric("📈 Est. Profit", "—")

    product_info.info(message)
    quality_info.empty()
    render_bins("")
    render_history()


# ============================================================
# CAMERA FEED
# ============================================================

def render_camera():
    camera = st.session_state.get("camera")

    if not start_camera:
        if camera is not None:
            camera.release()
            del st.session_state.camera
        st.session_state.camera_error = None
        st.session_state.camera_result = None
        st.session_state.camera_result_frame = None
        show_waiting()
        camera_placeholder.markdown(
            """
<div style="background:linear-gradient(145deg,#1e2130,#252840);
            border:2px dashed #2d3250;border-radius:16px;
            height:340px;display:flex;flex-direction:column;
            align-items:center;justify-content:center;text-align:center;">
  <div style="font-size:4rem;">📷</div>
  <div style="color:#546e7a;font-size:1.1rem;margin-top:12px;font-weight:600;">
    Camera feed will appear here
  </div>
  <div style="color:#37474f;font-size:0.88rem;margin-top:8px;">
    Enable <b style="color:#78909c;">📷 Start Laptop Camera</b> in the sidebar
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        return

    camera_error = st.session_state.camera_error
    if camera_error:
        st.error(camera_error)
        return

    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            st.session_state.camera_error = (
                "❌ Camera could not be opened. Please check your webcam connection."
            )
            st.error(st.session_state.camera_error)
            return
        st.session_state.camera = camera
        st.session_state.camera_result = None
        st.session_state.camera_result_frame = None
        st.session_state.camera_error = None
        st.session_state.detection_history = st.session_state.detection_history[-MAX_HISTORY:]

    status = st.empty()
    result = st.session_state.camera_result
    if result is not None:
        elapsed = time.time() - st.session_state.camera_result_shown_at
        if elapsed < hold_seconds:
            status.success(f"✅ Detected — resuming scan in {hold_seconds - elapsed:.1f}s")
            camera_placeholder.image(
                st.session_state.camera_result_frame,
                channels="RGB",
                width="stretch",
            )
            show_result(result)
            render_history()
            return

        st.session_state.camera_result = None
        st.session_state.camera_result_frame = None

    success, frame = camera.read()
    if not success:
        camera.release()
        del st.session_state.camera
        st.session_state.camera_error = "❌ Could not read camera frame."
        st.error(st.session_state.camera_error)
        return

    frame = cv2.flip(frame, 1)
    processed_frame, detections = process_frame(frame)
    processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

    camera_placeholder.image(
        processed_frame,
        channels="RGB",
        width="stretch",
    )

    valid = next(
        (
            detection
            for detection in detections
            if detection.get("confidence", 0.0) >= min_conf
        ),
        None,
    )
    if valid is None:
        status.info("🔎 Scanning for produce…")
        show_waiting("🔎 Scanning… hold produce steady in view.")
        return

    result = {**valid, "_time": time.strftime("%H:%M:%S")}
    st.session_state.camera_result = result
    st.session_state.camera_result_shown_at = time.time()
    st.session_state.camera_result_frame = processed_frame.copy()
    st.session_state.detection_history.append(result)
    st.session_state.detection_history = st.session_state.detection_history[-MAX_HISTORY:]

    status.success("✅ Produce detected — showing result")
    show_result(result)
    render_history()


if "camera_result" not in st.session_state:
    st.session_state.camera_result = None
if "camera_result_frame" not in st.session_state:
    st.session_state.camera_result_frame = None
if "camera_error" not in st.session_state:
    st.session_state.camera_error = None

camera_fragment = st.fragment(
    run_every=FRAME_DELAY if start_camera else None,
    key="camera-feed",
)(render_camera)
camera_fragment()
