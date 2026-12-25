"""
QuickPick AI — Hugging Face Space app (Gradio).

Brings the full QuickPick AI pipeline (YOLO detection + colour/size/shape/defect
analysis + quality grading + price/profit + software sorting) into a Gradio UI
that runs on a Hugging Face Space with CPU, a zero-code Gradio SDK, and a
~39 MB YOLO model (well under the 1 GB Space git limit).

The original frontend (web/index.html + web_api.py) uses a live camera and an
HTTPS backend, which a static Space cannot run.  This Gradio wrapper is the
native replacement: upload a photo (or use the webcam) and get back:

  - the annotated image (bounding boxes with quality colours)
  - the detected produce name, grade (A/B/C), score, and every physical metric
  - the software-sorted bin (B1/B2/B3)
"""

import base64
import io
import time

import cv2
import numpy as np
import gradio as gr

from quickpick_engine import process_frame

BIN_NAMES = {
    "B1": "Premium (Grade A)",
    "B2": "Standard (Grade B)",
    "B3": "Low grade (Grade C)",
}

ENGINE_README = """# QuickPick AI — Smart Produce Grading & Sorting

Upload a photo of fruit or vegetables (or use your webcam) and QuickPick AI will:

1. **Detect** each produce item with a YOLO model
2. **Grade** it A / B / C from colour, size, shape, depth and defect analysis
3. **Price** it with the built-in ₹/kg market table (grade-adjusted)
4. **Sort** it into a virtual bin (B1 Premium / B2 Standard / B3 Low grade)

The model loads once on startup; the first photo may take a little longer.
"""


def draw_detections(frame, detections):
    """Draw coloured boxes + info text, mirroring the local engine output."""
    display = frame.copy()
    h, w = frame.shape[:2]
    box_color = {"A": (34, 197, 94), "B": (245, 185, 66), "C": (248, 113, 113)}
    for d in detections:
        x, y, bw, bh = d["box"]
        x1, y1 = int(x * w), int(y * h)
        x2, y2 = int((x + bw) * w), int((y + bh) * h)
        grade = d.get("quality", "C")
        color = box_color.get(grade, (255, 255, 255))
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        label = f"{d['product']} {d['confidence']:.2f}"
        cv2.putText(display, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return display


def annotate_and_report(frame, detections):
    """Return (annotated image, readable report lines) for the UI."""
    display = draw_detections(frame, detections)
    lines = []
    for i, d in enumerate(detections, 1):
        lines.append(
            f"{i}. {d['product']} — Grade {d['quality']} ({d['score']}/100)\n"
            f"   Confidence {d['confidence']:.0%}  ·  {d['colour']} / {d['shape']} / {d['size']}\n"
            f"   Defect {d['defect']} ({d['defect_percentage']}%)  ·  Depth {d['depth']:.1f}\n"
            f"   Price ₹{d['market_price']}  ·  Profit ₹{d['profit']}  ·  Bin {d['bin']}"
        )
    return display, "\n\n".join(lines)


def analyze_image(image):
    """Main Gradio callback: run the engine, return outputs."""
    if image is None:
        raise gr.Error("Please upload a photo or enable your webcam.")

    # Gradio passes RGB numpy arrays; the engine expects BGR.
    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    started = time.time()
    annotated, detections = process_frame(frame)
    elapsed = round(time.time() - started, 2)

    if not detections:
        return (
            annotated[:, :, ::-1],  # BGR -> RGB for display
            "No produce detected. Try a clearer, closer photo.",
            "—",
            "—",
        )

    display, report = annotate_and_report(frame, detections)

    best = max(detections, key=lambda d: d.get("confidence", 0.0))
    bins = {}
    for b in BIN_NAMES:
        bins[b] = sum(1 for d in detections if d.get("bin") == b)
    bin_summary = "  ·  ".join(
        f"{name}: {count}" for name, count in bins.items()
    )

    summary = (
        f"{len(detections)} item(s) — "
        f"best: {best['product']} Grade {best['quality']} "
        f"({best['score']}/100, {best['confidence']:.0%} conf)\n"
        f"Bins → {bin_summary}\n"
        f"Inference: {elapsed}s"
    )

    return display, report, summary, str(best["bin"])


with gr.Blocks(theme=gr.themes.Soft(), title="QuickPick AI") as demo:
    gr.Markdown("# 🍎 QuickPick AI — Produce Grading & Sorting")
    gr.Markdown(
        "Upload a **photo** (or use the **webcam** tab) of fruit or vegetables. "
        "The YOLO model detects each item, grades its quality A/B/C, "
        "prices it in ₹/kg, and sorts it into a bin."
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                label="Photo / Webcam",
                sources=["upload", "webcam"],
                type="numpy",
            )
            run_btn = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=1):
            output_image = gr.Image(label="Annotated result")
            output_summary = gr.Textbox(
                label="Summary", lines=3, interactive=False
            )
            output_report = gr.Textbox(
                label="Detailed analysis", lines=8, interactive=False
            )
            output_bin = gr.Textbox(label="Best item bin", interactive=False)

    run_btn.click(
        analyze_image,
        inputs=input_image,
        outputs=[output_image, output_report, output_summary, output_bin],
    )

    gr.Markdown("---")
    gr.Markdown(ENGINE_README)


if __name__ == "__main__":
    demo.launch()
