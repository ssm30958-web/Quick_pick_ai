# QuickPick AI — Smart Produce AI

Local AI prototype that detects fruits/vegetables with YOLO, analyses colour, size,
shape, depth and defects, then assigns a quality grade (A/B/C), market price (₹/kg),
estimated profit and a virtual sorting bin.

## Run the prototype

Always launch from this folder (the bundled `venv` already has all dependencies):

```bat
run_all.bat
```

This starts two servers:

| Server | URL | Purpose |
|---|---|---|
| Phone (HTTPS) | `https://192.168.31.40:8501` | Phone camera via WebRTC (accept the self-signed certificate warning) |
| Desktop (HTTP) | `http://localhost:8502` | Laptop webcam and full controls |

Other entry points:

- `run_web_ui.bat` — **final standalone web UI** (port 8503, HTTPS); works on desktop and phone
- `run_phone_https.bat` — Streamlit phone server only (port 8501)
- `.\venv\Scripts\python.exe main.py` — standalone OpenCV/YOLO camera demo (press `Q` to quit)
- `train_model.bat` — resume 40-class YOLO training (GPU if available)

Do not run `run_all.bat` and `run_phone_https.bat` at the same time: both use port 8501.
The launcher now checks ports and required files before starting.

## Final Web UI (`run_web_ui.bat`, 8503)

`web_api.py` serves the final design from `web/index.html` over HTTPS on port 8503.
Palette: `#0B1020` / `#141B30` / green `#22C55E` / amber `#F5B942` / red `#F87171`, Inter font.
Camera is on the left; result, sorting bins and audit trail on the right; single column on phones.

Features: scanning beam, smoothly interpolated bounding boxes, item flying to its bin,
`prefers-reduced-motion` support, and a CSV audit trail.

API:

- `GET  /api/health` — engine readiness
- `POST /detect` — raw JPEG **or** JSON `{"image":"data:image/jpeg;base64,..."}` →
  `{"detections":[{"box":[x,y,w,h],"product","confidence","grade","score","defect","price","profit","bin","sorted", ...}]}`
  `box` is fractional (0–1); `bin` is `B1|B2|B3`; `sorted` flips true only once per physical item.
- `GET  /api/audit.csv` — server-side CSV audit trail (also written to `audit_log.csv`)
- `POST /api/analyze` — legacy JSON endpoint (kept for existing consumers)

Camera access needs HTTPS (`cert.pem` / `key.pem`) or localhost. Port 8503 is separate
from the Streamlit dashboards (8501/8502).

## Files

- `quickpick_engine.py` — detection/analysis pipeline (YOLO + depth + grading)
- `web_api.py` — final web UI backend (`/detect`, `/api/health`, `/api/audit.csv`)
- `web/index.html` — final web UI (camera, results, bins, audit, animations)
- `dashboard.py` — desktop Streamlit dashboard
- `dashboard_phone.py` — phone Streamlit dashboard (WebRTC)
- `price_prediction.py` — ₹/kg price table and grade multipliers
- `software_sorting.py` — grade → virtual bin mapping (B1/B2/B3)
- `models/best.pt` — trained 40-class YOLO model
- `data/quickpick_dataset/quickpick_40_final/` — 40-class training dataset (`data.yaml` included)

## Rebuilding the dataset (optional)

```bat
.\venv\Scripts\python.exe rebuild_quickpick_57_final.py
.\venv\Scripts\python.exe build_quickpick_40.py
```

The first script merges VegNet + LVIS sources into 57 classes (LVIS labels are remapped
by class name from their native 65-class space). The second removes 17 classes to
produce the 40-class dataset used by `models/best.pt`.

## Notes

- Depth estimation uses `Intel/dpt-hybrid-midas` from HuggingFace; if it cannot be
  downloaded, the app still runs with depth reported as `0.0`.
- The self-signed `cert.pem` / `key.pem` are valid for `localhost`, `127.0.0.1` and
  `192.168.31.40`. Regenerate them if the PC gets a different LAN IP.
