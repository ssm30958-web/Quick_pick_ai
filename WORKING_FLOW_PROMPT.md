# Prompt: QuickPick AI — working flow (diagram + slide)

Copy everything below this line into your AI/PPT/diagram tool.

---

You are a technical diagram designer. Produce a clear, accurate **working flow** for the project **QuickPick AI — Smart Produce Grading & Sorting**. Deliver three things:

1. A narrated step-by-step working flow (start to end).
2. An editable flowchart (Mermaid) of the real-time request.
3. A simplified 8-step flow suitable for one PPT slide.

Use only the facts below. Do not invent hardware, cloud services, databases, or numbers. The sorting bins are **virtual**; there is no conveyor, servo, or PLC. The app runs locally on a laptop and is opened over localhost/LAN.

## Components (label these boxes in the diagram)

- **Browser UI** — `web/index.html` (HTML/CSS/JS, canvas overlay, camera).
- **API server** — `web_api.py` (Starlette + Uvicorn), HTTPS on port **8503**.
- **AI engine** — `quickpick_engine.py` (YOLO detector + monocular depth + OpenCV analysis).
- **Models** — `models/best.pt` (40-class YOLO, ~38 MB) and `Intel/dpt-hybrid-midas` (depth).
- **Tracker + router** — in-memory IoU tracker inside the API; `software_sorting.assign_bin()` maps grade → bin.
- **Audit store** — `audit_log.csv` on disk, served by `GET /api/audit.csv`.

## Stage 0 — Startup

1. User runs `run_web_ui.bat` (or `python web_api.py`).
2. The server checks that `web/index.html` exists, then loads `models/best.pt` into YOLO and moves it to the GPU if available (RTX 4050; CPU fallback supported).
3. It loads the depth-estimation pipeline (`Intel/dpt-hybrid-midas`). If that fails, depth is disabled and the app keeps working.
4. Uvicorn serves HTTPS on **8503** using the self-signed `cert.pem` / `key.pem`, printing the local and LAN URLs.
5. The browser opens `https://localhost:8503` (or the LAN URL / QR on a phone) and the user accepts the certificate warning.

## Stage 1 — Page load and readiness

1. `GET /` returns the single-page UI from `web/index.html`.
2. The JavaScript starts a `requestAnimationFrame` draw loop for the box overlay.
3. It calls `GET /api/health` immediately and then every 15 s. The status pill shows **AI ready**, **Loading AI…**, or **Backend offline**.
4. Camera is off until the user clicks **Start camera**.

## Stage 2 — Camera start

1. The page calls `navigator.mediaDevices.getUserMedia` with the rear camera preferred (ideal 1280×720).
2. This requires **localhost or HTTPS**; otherwise the UI shows "Camera needs localhost or HTTPS".
3. On success the video plays, the placeholder hides, the scanning-beam animation starts, and a timer begins firing every **320 ms**.
4. If permission is blocked, the hint shows the error name and the status pill turns red.

## Stage 3 — Frame capture (browser)

1. `captureAndDetect()` does nothing if a request is already in flight (in-flight guard) or if video dimensions are not ready.
2. It draws the current video frame onto an offscreen canvas resized to **640 px width** (height keeps aspect ratio).
3. It encodes the canvas to **JPEG at quality 0.72**.
4. It sends `POST /detect` with `Content-Type: image/jpeg` and the raw JPEG body.
   (The API also accepts JSON `{"image": "data:image/jpeg;base64,..."}` for other clients.)

## Stage 4 — API receive and validate

1. `/detect` checks the engine. If models are still loading or failed, it returns **503** with a message.
2. It reads the raw body (or JSON base64) and decodes it with OpenCV. A bad frame returns **400**.
3. It runs the work in a threadpool and takes a lock, so GPU inference is serialised (one frame at a time).

## Stage 5 — AI inference and per-item analysis

`quickpick_engine.process_frame(frame)` runs this order:

1. **Depth map** — run the depth pipeline on the full frame.
2. **Detection** — YOLO predicts at confidence **0.40**, returning boxes, classes and confidences.
3. For each detection:
   - clamp the box to the image and crop the item;
   - **size** from box area (Small < 15,000 px², Medium < 50,000 px², else Large);
   - **depth** = mean depth inside the crop;
   - **colour** = HSV median of the centre 60% (glare/shadow excluded);
   - **shape** = aspect ratio + Otsu contour circularity (Round/Oval/Long/Tall);
   - **defect** = adaptive dark-pixel percentage (Low ≤ 6%, Medium 6–15%, High > 15%);
   - **sanity corrections** (e.g. purple apple/pear/tomato/potato → Onion; brown apple/pear/tomato/melon/orange/pumpkin → Potato; elongated orange pear/apple/potato → Carrot);
   - **quality score** starts at 100, subtracts `min(defect% × 2, 50)`, −10 for Medium, −25 for High, −10 for odd shape, −10 for Unknown/Dark/Black, −15 for Gray, clamped 0–100;
   - **grade** = A ≥ 80, B ≥ 60, C < 60;
   - **price** = base ₹/kg for the class × grade multiplier (A 1.0, B 0.80, C 0.50);
   - **profit** = price − procurement cost (60% of the Grade-A price);
   - **bin** = `assign_bin(grade)` → B1 Premium / B2 Standard / B3 Low Grade;
   - **normalised box** `[x, y, w, h]` in 0–1 image space.
4. Returns the annotated copy of the frame (used by the legacy endpoint) and the detection list.

## Stage 6 — Tracking: sort each physical item only once

1. Timestamp **after** inference, so slow frames do not expire their own tracks.
2. Delete tracks not seen for **4 s**.
3. For each detection, compare its box against unused tracks using IoU (match threshold **0.12**, plus a 0.05 bonus for the same product).
4. **Match** → reuse the existing ID, update its box, product and last-seen time.
   **No match** → create a new ID and mark it unsorted.
5. If the track is not yet sorted, set `sorted = true`; this is the only moment the item is routed and logged. Later frames carrying the same ID report `sorted: true` but are not counted or written again.
6. Newly sorted rows are appended to `audit_log.csv` with columns: `timestamp, id, product, grade, score, defect, price, profit, bin` (header written once).

## Stage 7 — Response

The API returns:

```json
{"detections":[{"box":[x,y,w,h],"product":"","confidence":0.0,"grade":"A|B|C","score":0,"defect":0,"price":0,"profit":0,"bin":"B1|B2|B3","sorted":false}]}
```

`box` is fractional (0–1). Extra UI-only fields (`id`, `colour`, `size`, `shape`, `defect_level`) are also included.

## Stage 8 — Browser render

1. For every detection, update its smoothed box target; the draw loop eases the current box toward the target (factor 0.28) and redraws rounded boxes each animation frame.
2. Box colour follows grade: green `#22C55E` (A), amber `#F5B942` (B), red `#F87171` (C); label shows product and confidence.
3. The **Current item** card shows the highest-confidence detection: product, confidence, grade badge, score bar, defect %, price, profit, colour/shape.
4. If `sorted` is seen for a **new id**, increment that bin's count, pop the bin, and (unless reduced motion) fly a chip from the grade badge to the bin. Add a row to the on-screen audit table (newest first, max 25 rows).
5. Boxes for items not seen for ~900 ms are removed.

## Stage 9 — Audit download

- **Download CSV** calls `GET /api/audit.csv`.
- The server streams `audit_log.csv` if it exists, otherwise just the header.
- If the server file has no data rows, the UI falls back to the real rows collected in this browser session.

## Failure and edge branches (show these in the diagram)

| Situation | Behaviour |
|---|---|
| Engine still loading / failed | `503`; pill shows Loading / offline |
| Bad or empty image | `400`; UI shows "AI error — retrying" |
| Camera blocked / no HTTPS | Hint message; no capture loop |
| No detections in frame | Result card empty; stale boxes fade after ~900 ms |
| Many items | All boxes drawn; result card shows the highest confidence |
| Same item in later frames | Same tracker ID; `sorted` stays true; no new audit row |
| Item leaves for > 4 s and returns | New ID, counted again (known limitation) |
| `prefers-reduced-motion` | No beam, no fly animation, instant box updates |

## Timing (include in the diagram or notes)

- Capture/poll interval: **320 ms**, with an in-flight guard.
- Inference: **0.4–0.5 s** per frame steady state (~2 updates/s on screen).
- First cold frame: ~**3 s** (model warm-up).
- Track TTL: **4 s**; match threshold: **0.12**.

## Mermaid flowchart (render this exactly)

```mermaid
flowchart TD
    A[User runs run_web_ui.bat] --> B[Load YOLO best.pt + depth model]
    B --> C[Serve index.html over HTTPS :8503]
    C --> D[Browser loads UI + GET /api/health]
    D --> E{User clicks Start camera}
    E -->|Permission OK| F[Video plays, scanning beam on]
    E -->|Blocked| E1[Show camera error] --> E
    F --> G[Every 320 ms: capture 640px JPEG q0.72]
    G --> H[POST /detect]
    H --> I{Engine ready?}
    I -->|No| I1[503 -> UI retries] --> G
    I -->|Yes| J[Decode frame]
    J --> K[YOLO detect conf 0.40 + depth map]
    K --> L[Per item: colour, size, shape, depth, defect]
    L --> M[Sanity corrections]
    M --> N[Score 0-100 -> Grade A/B/C]
    N --> O[Price x grade multiplier -> Profit]
    O --> P[assign_bin -> B1/B2/B3]
    P --> Q{IoU match with existing track?}
    Q -->|Yes, same item| R[Reuse ID, sorted stays true]
    Q -->|No| S[New ID, mark sorted once]
    S --> T[Append row to audit_log.csv]
    R --> U[Return JSON detections]
    T --> U
    U --> V[Draw smooth boxes + result card]
    V --> W{sorted flag new?}
    W -->|Yes| X[Increment bin, fly chip, audit row]
    W -->|No| Y[Keep UI state]
    X --> G
    Y --> G
```

## Mermaid sequence diagram (optional second visual)

```mermaid
sequenceDiagram
    participant B as Browser UI
    participant A as API (Starlette :8503)
    participant E as AI Engine
    participant C as audit_log.csv
    B->>A: GET / (index.html)
    B->>A: GET /api/health (every 15 s)
    loop Every 320 ms while camera runs
        B->>A: POST /detect (JPEG 640px)
        A->>E: process_frame(frame)
        E->>E: depth + YOLO + colour/size/shape/defect
        E->>E: score -> grade -> price -> bin
        E-->>A: detections (box, grade, score, ...)
        A->>A: IoU tracking, sorted once
        A->>C: append newly sorted rows
        A-->>B: JSON detections
        B->>B: smooth boxes, result card, bins, fly chip
    end
    B->>A: GET /api/audit.csv
    A-->>B: CSV download
```

## Simplified 8-step flow for the slide

1. **See** — camera views the produce.
2. **Capture** — browser grabs a 640 px frame every 320 ms.
3. **Detect** — YOLO finds the item and names it (40 classes).
4. **Analyse** — colour, size, shape, depth and defect are measured.
5. **Grade** — a 0–100 score becomes Grade A, B or C.
6. **Price** — grade-adjusted ₹/kg and profit are calculated.
7. **Sort** — `assign_bin` routes it to B1/B2/B3, once per physical item.
8. **Show & log** — live dashboard updates and a CSV audit row is written.

## Output format

- A clean left-to-right or top-to-bottom flowchart with labelled arrows.
- One colour per outcome: green for A/B1, amber for B/B2, red for C/B3, neutral for infrastructure.
- Short labels on the diagram; full explanations in the notes.
- No invented components. If something is not in this brief, do not draw it.
