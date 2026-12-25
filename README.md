---
title: QuickPick AI
emoji: 🍎
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# QuickPick AI — Smart Produce Grading & Sorting

**Live web app:** <https://quickpickai.netlify.app/>  
**Direct in-browser app:** <https://santoshaaaaa-quick-pick-ai.static.hf.space/>

Upload a photo of fruit or vegetables (or use your webcam) and QuickPick AI will:

1. **Detect** each item with a 40-class YOLO model (`models/best.pt`)
2. **Analyse** colour, size, shape, defect percentage and (optionally) depth
3. **Grade** quality as A / B / C from a 0–100 score
4. **Price** each item in ₹/kg with grade-adjusted market prices and profit
5. **Sort** each item into a virtual bin: `B1 - Premium`, `B2 - Standard`, `B3 - Low Grade`

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Open the printed local URL (default http://127.0.0.1:7860).

## Optional: depth estimation

Monocular depth (`Intel/dpt-hybrid-midas`) is disabled by default in `app.py`
so the Space stays fast on CPU. To enable it:

```bash
pip install transformers
set QUICKPICK_DEPTH=1      # PowerShell: $env:QUICKPICK_DEPTH="1"
python app.py
```

## Other interfaces in the repo

- Public web app / landing page — <https://quickpickai.netlify.app/>
- `web_api.py` + `web/index.html` — live camera web UI over HTTPS (port 8503)
- `dashboard.py` — Streamlit desktop dashboard (port 8502)
- `dashboard_phone.py` — Streamlit WebRTC phone dashboard (port 8501)
- Streamlit/WebRTC/depth dependencies are listed in `requirements-local.txt`
