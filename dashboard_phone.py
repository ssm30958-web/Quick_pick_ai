"""
QuickPick AI - Phone / Remote Dashboard
WebRTC-based streaming for phone cameras.
"""

import os
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import av
import time
import threading
import streamlit as st

from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
from quickpick_engine import process_frame


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="QuickPick AI — Phone",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# CUSTOM CSS — MOBILE-FRIENDLY DARK THEME
# ============================================================

st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0f1117 0%, #1a1d2e 50%, #0f1117 100%);
    color: #e0e0e0;
}
.qp-header {
    background: linear-gradient(90deg, #00c853, #00897b, #0288d1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.2rem;
    font-weight: 900;
    letter-spacing: 1px;
    margin-bottom: 0;
}
.qp-subheader {
    color: #78909c;
    font-size: 0.92rem;
    margin-top: -4px;
}
[data-testid="metric-container"] {
    background: linear-gradient(145deg, #1e2130, #252840);
    border: 1px solid #2d3250;
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
[data-testid="metric-container"] label {
    color: #90caf9 !important;
    font-size: 0.74rem !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 1.35rem !important;
    font-weight: 700;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12151f 0%, #1a1d2e 100%) !important;
    border-right: 1px solid #2d3250;
}
hr { border-top: 1px solid #2d3250 !important; }
.section-title {
    font-size: 1.0rem;
    font-weight: 700;
    color: #90caf9;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 10px;
    padding-bottom: 6px;
    border-bottom: 2px solid #2d3250;
}
.info-row {
    display: flex;
    justify-content: space-between;
    padding: 7px 0;
    border-bottom: 1px solid #2d3250;
    font-size: 0.88rem;
}
.info-label { color: #78909c; font-weight: 600; }
.info-value { color: #e0e0e0; font-weight: 500; text-align: right; }
.bin-card {
    border-radius: 12px;
    padding: 14px 12px;
    text-align: center;
    font-weight: 700;
    font-size: 0.92rem;
    margin-bottom: 6px;
}
.bin-a        { background:#0a2818; border:2px solid #00c853; color:#00c853; }
.bin-a-active { background:#1b5e20; border:2px solid #00e676; color:#fff;
                box-shadow: 0 0 24px rgba(0,230,118,0.5);
                animation: pulse-green 1.5s infinite; }
.bin-b        { background:#1a1a0a; border:2px solid #ffd600; color:#ffd600; }
.bin-b-active { background:#3e3700; border:2px solid #ffea00; color:#fff;
                box-shadow: 0 0 24px rgba(255,234,0,0.5);
                animation: pulse-yellow 1.5s infinite; }
.bin-c        { background:#1a0a0a; border:2px solid #ff5252; color:#ff5252; }
.bin-c-active { background:#5c0000; border:2px solid #ff1744; color:#fff;
                box-shadow: 0 0 24px rgba(255,23,68,0.5);
                animation: pulse-red 1.5s infinite; }
@keyframes pulse-green  { 0%,100%{box-shadow:0 0 16px rgba(0,230,118,0.4);} 50%{box-shadow:0 0 34px rgba(0,230,118,0.8);} }
@keyframes pulse-yellow { 0%,100%{box-shadow:0 0 16px rgba(255,234,0,0.4);} 50%{box-shadow:0 0 34px rgba(255,234,0,0.8);} }
@keyframes pulse-red    { 0%,100%{box-shadow:0 0 16px rgba(255,23,68,0.4);} 50%{box-shadow:0 0 34px rgba(255,23,68,0.8);} }
.badge { display:inline-block; padding:2px 9px; border-radius:20px; font-size:0.72rem; font-weight:700; }
.badge-green  { background:#0d3320; color:#00e676; border:1px solid #00c853; }
.badge-yellow { background:#2e2900; color:#ffea00; border:1px solid #ffd600; }
.badge-red    { background:#3e0000; color:#ff5252; border:1px solid #ff1744; }
[data-testid="stImage"] img { border-radius: 12px; }
::-webkit-scrollbar { width:6px; }
::-webkit-scrollbar-track { background:#0f1117; }
::-webkit-scrollbar-thumb { background:#2d3250; border-radius:3px; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DEFAULTS
# ============================================================

DEFAULT_HOLD_SECONDS = 3.0
DEFAULT_MIN_CONF     = 0.50
RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


# ============================================================
# HEADER
# ============================================================

col_logo, col_title = st.columns([1, 9])
with col_logo:
    st.markdown("<div style='font-size:2.8rem;margin-top:8px;'>📱</div>", unsafe_allow_html=True)
with col_title:
    st.markdown('<p class="qp-header">QuickPick AI — Phone</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="qp-subheader">Point your camera at any fruit or vegetable for instant AI analysis</p>',
        unsafe_allow_html=True,
    )


# ============================================================
# CAMERA SELECTION
# ============================================================

camera_choice = st.radio(
    "📷 **Camera**",
    ["📸 Back Camera (Rear)", "🤳 Front Camera (Selfie)"],
    index=0, horizontal=True,
)
facing_mode = "environment" if "Back" in camera_choice else "user"

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Controls")

    hold_seconds = st.slider(
        "⏱ Result hold time (s)",
        min_value=1.0, max_value=10.0,
        value=DEFAULT_HOLD_SECONDS, step=0.5,
    )

    min_conf = st.slider(
        "🎯 Min confidence",
        min_value=0.10, max_value=0.90,
        value=DEFAULT_MIN_CONF, step=0.05,
    )

    st.markdown("---")
    st.markdown("""
**🔬 AI Pipeline:**

🎯 YOLO (57 produce classes)  
🎨 Centre-Sampled Colour  
📏 Size & Contour Shape  
👁️ Depth Estimation  
🔍 Adaptive Defect Detection  
🏆 Grade A / B / C Scoring  
💰 Dynamic Pricing & Profit  
📦 Virtual Bin Sorting  
""")


# ============================================================
# SHARED STATE
# ============================================================

if "shared" not in st.session_state:
    st.session_state.shared = {
        "result":      None,
        "result_time": 0.0,
        "lock":        threading.Lock(),
    }

shared = st.session_state.shared


# ============================================================
# VIDEO PROCESSOR
# ============================================================

class QuickPickProcessor:
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        processed, detections = process_frame(img)

        if detections:
            best = detections[0]
            if best.get("confidence", 0.0) >= min_conf:
                with shared["lock"]:
                    now = time.time()
                    if now - shared["result_time"] > hold_seconds:
                        shared["result"]      = best
                        shared["result_time"] = now

        return av.VideoFrame.from_ndarray(processed, format="bgr24")


# ============================================================
# WEBRTC STREAMER
# ============================================================

ctx = webrtc_streamer(
    key=f"quickpick-phone-{facing_mode}",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIG,
    video_processor_factory=QuickPickProcessor,
    media_stream_constraints={
        "video": {"facingMode": facing_mode},
        "audio": False,
    },
    async_processing=True,
)

st.divider()


# ============================================================
# LIVE RESULT PANELS
# ============================================================

st.markdown('<div class="section-title">🔍 Live Product & Pricing Analysis</div>', unsafe_allow_html=True)

status_box = st.empty()

row1_col1, row1_col2 = st.columns(2)
product_box = row1_col1.empty()
quality_box = row1_col2.empty()

row2_col1, row2_col2 = st.columns(2)
price_box   = row2_col1.empty()
profit_box  = row2_col2.empty()

st.divider()

colA, colB = st.columns(2)
with colA:
    st.markdown('<div class="section-title">📋 Product Details</div>', unsafe_allow_html=True)
    product_info = st.empty()
with colB:
    st.markdown('<div class="section-title">🏷️ Quality & Pricing</div>', unsafe_allow_html=True)
    quality_info = st.empty()

st.divider()
st.markdown('<div class="section-title">📦 Virtual Sorting Bins</div>', unsafe_allow_html=True)
bin_placeholder = st.empty()


# ============================================================
# HELPERS
# ============================================================

def grade_badge(grade):
    g = str(grade).upper()
    if g == "A":   return '<span class="badge badge-green">Grade A ★</span>'
    elif g == "B": return '<span class="badge badge-yellow">Grade B</span>'
    else:          return '<span class="badge badge-red">Grade C</span>'


def render_bins(bin_code):
    bc = str(bin_code)
    a_cls = "bin-a-active" if bc.startswith("B1") else "bin-a"
    b_cls = "bin-b-active" if bc.startswith("B2") else "bin-b"
    c_cls = "bin-c-active" if bc.startswith("B3") else "bin-c"

    bin_placeholder.markdown(f"""
<div class="bin-card {a_cls}">
    🏆 B1 — PREMIUM · Grade A<br>
    <span style="font-size:0.78rem;font-weight:400;opacity:0.8;">Full market price</span>
    {"<br><span style='font-size:0.72rem;'>⚡ ACTIVE</span>" if bc.startswith("B1") else ""}
</div>
<div class="bin-card {b_cls}" style="margin-top:8px;">
    🥈 B2 — STANDARD · Grade B<br>
    <span style="font-size:0.78rem;font-weight:400;opacity:0.8;">Slight blemishes — 20% off</span>
    {"<br><span style='font-size:0.72rem;'>⚡ ACTIVE</span>" if bc.startswith("B2") else ""}
</div>
<div class="bin-card {c_cls}" style="margin-top:8px;">
    📦 B3 — LOW GRADE · Grade C<br>
    <span style="font-size:0.78rem;font-weight:400;opacity:0.8;">Clearance / processing</span>
    {"<br><span style='font-size:0.72rem;'>⚡ ACTIVE</span>" if bc.startswith("B3") else ""}
</div>
""", unsafe_allow_html=True)


def render_scanning():
    status_box.info("🔎 **Scanning…** Point camera at a fruit or vegetable.")
    product_box.metric("🛒 Product",    "Waiting…")
    quality_box.metric("🏆 Quality",    "—")
    price_box.metric("💰 Market Price", "—")
    profit_box.metric("📈 Est. Profit", "—")
    product_info.info("Waiting for produce in camera view…")
    quality_info.info("Quality, defect & pricing will appear here.")
    render_bins("")


def render_detection(data, remaining):
    grade  = data.get("quality", "C")
    price  = data.get("market_price", 0)
    profit = data.get("profit", 0)
    score  = data.get("score", 0)
    conf   = data.get("confidence", 0)

    status_box.success(f"✅ **Produce Identified!** Result held for {remaining:.1f}s")

    product_box.metric("🛒 Product",    str(data.get("product", "—")))
    quality_box.metric("🏆 Quality",    f"Grade {grade} ({score}/100)")
    price_box.metric("💰 Market Price", f"₹{price}")
    profit_box.metric("📈 Est. Profit", f"₹{profit:.1f}")

    product_info.markdown(f"""
<div style="background:#1e2130;border-radius:12px;padding:14px 16px;border:1px solid #2d3250;">
  <div class="info-row"><span class="info-label">🔖 Item</span><span class="info-value"><b>{data.get('product')}</b></span></div>
  <div class="info-row"><span class="info-label">🎯 Confidence</span><span class="info-value">{conf:.1%}</span></div>
  <div class="info-row"><span class="info-label">🎨 Colour</span><span class="info-value">{data.get('colour','—')}</span></div>
  <div class="info-row"><span class="info-label">📐 Size</span><span class="info-value">{data.get('size','—')}</span></div>
  <div class="info-row"><span class="info-label">🔷 Shape</span><span class="info-value">{data.get('shape','—')}</span></div>
  <div class="info-row" style="border-bottom:none;"><span class="info-label">👁️ Depth</span><span class="info-value">{data.get('depth',0):.2f}</span></div>
</div>
""", unsafe_allow_html=True)

    quality_info.markdown(f"""
<div style="background:#1e2130;border-radius:12px;padding:14px 16px;border:1px solid #2d3250;">
  <div class="info-row"><span class="info-label">🏅 Grade</span><span class="info-value">{grade_badge(grade)}</span></div>
  <div class="info-row"><span class="info-label">📊 Score</span><span class="info-value">{score}/100</span></div>
  <div class="info-row"><span class="info-label">🔍 Defect</span><span class="info-value">{data.get('defect','—')}</span></div>
  <div class="info-row"><span class="info-label">📉 Defect %</span><span class="info-value">{data.get('defect_percentage',0):.1f}%</span></div>
  <div class="info-row"><span class="info-label">💰 Price</span><span class="info-value">₹{price}</span></div>
  <div class="info-row" style="border-bottom:none;"><span class="info-label">📈 Profit</span><span class="info-value">₹{profit:.1f}</span></div>
</div>
""", unsafe_allow_html=True)

    render_bins(data.get("bin", ""))


# ============================================================
# LIVE UPDATE LOOP
# ============================================================

if ctx.state.playing:
    while ctx.state.playing:
        with shared["lock"]:
            last_data = shared["result"]
            last_time = shared["result_time"]

        now     = time.time()
        elapsed = now - last_time

        if last_data is not None and elapsed < hold_seconds:
            render_detection(last_data, hold_seconds - elapsed)
        else:
            with shared["lock"]:
                shared["result"] = None
            render_scanning()

        time.sleep(0.2)
else:
    render_scanning()
