"""
web_api.py
----------
HTTPS backend for the QuickPick AI web frontend.

Serves the web UI from ./web (index.html) on port 8503 and exposes:

  GET  /api/health     - engine readiness
  POST /detect         - JPEG in, tracked detections out (see index.html)
  POST /api/analyze    - legacy JSON endpoint (kept for existing consumers)
  GET  /api/audit.csv  - server-side CSV audit trail of sorted items

Quality, pricing and bin routing all come from the real engine
(quickpick_engine.py + software_sorting.py). No fake data.
"""

import csv
import socket
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import base64

import cv2
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from software_sorting import assign_bin


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "web"
CERT_FILE = PROJECT_ROOT / "cert.pem"
KEY_FILE = PROJECT_ROOT / "key.pem"
AUDIT_FILE = PROJECT_ROOT / "audit_log.csv"

PORT = 8503

# Tracking: keep a stable identity per physical item so an item is only
# reported "sorted" once, no matter how many frames it appears in.
TRACK_TTL = 4.0        # seconds an unseen track survives
IOU_MATCH = 0.12       # min overlap to treat as the same physical item

AUDIT_HEADER = [
    "timestamp", "id", "product", "grade", "score",
    "defect", "price", "profit", "bin",
]

_state = {
    "engine": None,
    "error": None,
    "lock": threading.Lock(),   # serialise GPU inference + tracking
    "tracks": {},               # id -> {box, product, last, sorted, logged}
    "next_id": 1,
}


@asynccontextmanager
async def lifespan(app: Starlette):
    """Load the heavy AI models once, on startup, off the event loop."""

    def load_engine():
        import quickpick_engine

        return quickpick_engine

    try:
        _state["engine"] = await run_in_threadpool(load_engine)
        print("[web_api] AI engine ready.")
    except Exception as exc:
        _state["error"] = str(exc)
        print(f"[web_api] ERROR: AI engine failed to load: {exc}")
    yield


def get_local_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _decode_image(data: str):
    """Decode a raw base64 string or a data: URL into a BGR frame."""
    if "," in data:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode the uploaded image")
    return frame


def _decode_bytes(raw: bytes):
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode the uploaded JPEG")
    return frame


def _encode_image(frame) -> str:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


async def _read_frame(request: Request):
    """Accept a raw JPEG body, or JSON with a base64/data-URL image."""
    ctype = request.headers.get("content-type", "")
    if "application/json" in ctype:
        payload = await request.json()
        data = payload.get("image") or payload.get("frame")
        if not isinstance(data, str) or not data:
            raise ValueError("Missing 'image' in JSON body")
        return _decode_image(data)

    body = await request.body()
    if not body:
        raise ValueError("Empty request body")
    return _decode_bytes(body)


# ---------------------------------------------------------------------------
# Tracking + detection formatting
# ---------------------------------------------------------------------------

def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _bin_code(grade: str) -> str:
    # software_sorting.assign_bin is the single routing authority.
    return str(assign_bin(grade)).split(" ")[0]


def _append_audit(rows) -> None:
    new_file = not AUDIT_FILE.exists()
    with open(AUDIT_FILE, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(AUDIT_HEADER)
        for row in rows:
            writer.writerow([
                row["_ts"], row["id"], row["product"], row["grade"],
                row["score"], row["defect"], row["price"], row["profit"],
                row["bin"],
            ])


def _process(engine, frame):
    """Run inference, track identities, and format the /detect response."""
    timestamp = datetime.now().isoformat(timespec="seconds")

    with _state["lock"]:
        _, detections = engine.process_frame(frame)

        # Timestamp *after* inference so slow frames don't expire their tracks.
        now = time.monotonic()

        tracks = _state["tracks"]
        for tid in [t for t, tr in tracks.items() if now - tr["last"] > TRACK_TTL]:
            del tracks[tid]

        used = set()
        out = []
        audit_rows = []

        for det in detections:
            box = det.get("box") or [0.0, 0.0, 1.0, 1.0]
            product = det.get("product", "")

            # Match against an existing (unused) track by overlap.
            best_id, best_iou = None, 0.0
            for tid, tr in tracks.items():
                if tid in used:
                    continue
                score = _iou(box, tr["box"])
                if tr.get("product") == product:
                    score += 0.05  # prefer same-product matches on overlap
                if score > best_iou:
                    best_iou, best_id = score, tid

            if best_id is not None and best_iou >= IOU_MATCH:
                tid = best_id
                tr = tracks[tid]
                tr["box"] = box
                tr["product"] = product
                tr["last"] = now
            else:
                tid = _state["next_id"]
                _state["next_id"] += 1
                tr = {"box": box, "product": product, "last": now,
                      "sorted": False, "logged": False}
                tracks[tid] = tr

            used.add(tid)

            grade = str(det.get("quality", "C"))
            bin_code = _bin_code(grade)

            # Route the item exactly once per physical identity.
            newly_sorted = False
            if not tr["sorted"]:
                tr["sorted"] = True
                newly_sorted = True

            row = {
                "id": tid,
                "box": [round(float(v), 4) for v in box],
                "product": product,
                "confidence": round(float(det.get("confidence", 0.0)), 4),
                "grade": grade,
                "score": round(float(det.get("score", 0.0)), 1),
                "defect": round(float(det.get("defect_percentage", 0.0)), 1),
                "price": round(float(det.get("market_price", 0.0)), 1),
                "profit": round(float(det.get("profit", 0.0)), 1),
                "bin": bin_code,
                "sorted": tr["sorted"],
                # Extra context for the UI (harmless additional fields).
                "colour": det.get("colour", ""),
                "size": det.get("size", ""),
                "shape": det.get("shape", ""),
                "defect_level": det.get("defect", ""),
            }
            out.append(row)

            if newly_sorted and not tr["logged"]:
                tr["logged"] = True
                audit_rows.append({**row, "_ts": timestamp})

        if audit_rows:
            _append_audit(audit_rows)

        return out


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

async def health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok" if _state["engine"] else "loading",
            "engine_ready": _state["engine"] is not None,
            "error": _state["error"],
        }
    )


async def detect(request: Request) -> JSONResponse:
    engine = _state["engine"]
    if engine is None:
        return JSONResponse(
            {"detail": _state["error"] or "AI engine is still loading"}, status_code=503
        )
    try:
        frame = await _read_frame(request)
        detections = await run_in_threadpool(_process, engine, frame)
        return JSONResponse({"detections": detections})
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)


async def analyze(request: Request) -> JSONResponse:
    """Legacy JSON endpoint kept for existing consumers."""
    engine = _state["engine"]
    if engine is None:
        return JSONResponse(
            {"detail": _state["error"] or "AI engine is still loading"}, status_code=503
        )
    try:
        payload = await request.json()
        frame = await run_in_threadpool(_decode_image, payload.get("image", ""))
        display_frame, detections = await run_in_threadpool(
            lambda: _analyze_locked(engine, frame)
        )
        floor = float(payload.get("min_confidence", 0.0))
        detections = [d for d in detections if float(d["confidence"]) >= floor]
        best = max(detections, key=lambda d: float(d["confidence"])) if detections else None
        return JSONResponse(
            {
                "detection": best,
                "detections": detections,
                "count": len(detections),
                "image": await run_in_threadpool(_encode_image, display_frame),
            }
        )
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)


def _analyze_locked(engine, frame):
    with _state["lock"]:
        return engine.process_frame(frame)


async def audit_csv(request: Request) -> Response:
    if not AUDIT_FILE.exists():
        return Response(",".join(AUDIT_HEADER) + "\r\n", media_type="text/csv")
    return FileResponse(
        AUDIT_FILE,
        media_type="text/csv",
        filename="quickpick_audit.csv",
    )


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/audit.csv", audit_csv, methods=["GET"]),
    Route("/detect", detect, methods=["POST"]),
    Route("/api/analyze", analyze, methods=["POST"]),
    Mount("/", app=StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static"),
]

app = Starlette(routes=routes, lifespan=lifespan)


def main() -> None:
    if not (FRONTEND_DIR / "index.html").is_file():
        raise FileNotFoundError(
            f"index.html not found in {FRONTEND_DIR}. "
            "Place your design at web/index.html (and any assets beside it)."
        )

    ip = get_local_ip()
    use_tls = CERT_FILE.is_file() and KEY_FILE.is_file()
    scheme = "https" if use_tls else "http"

    print("=" * 60)
    print("  QuickPick AI — Web UI")
    print("=" * 60)
    print(f"  Local:   {scheme}://localhost:{PORT}")
    print(f"  Network: {scheme}://{ip}:{PORT}")
    if use_tls:
        print("  (self-signed certificate — accept the browser warning)")
    else:
        print("  WARNING: cert.pem/key.pem missing — camera needs HTTPS!")
    print("  Press Ctrl+C to stop.")
    print("=" * 60)

    kwargs = {"host": "0.0.0.0", "port": PORT, "log_level": "info"}
    if use_tls:
        kwargs.update(ssl_certfile=str(CERT_FILE), ssl_keyfile=str(KEY_FILE))
    uvicorn.run(app, **kwargs)


if __name__ == "__main__":
    main()
