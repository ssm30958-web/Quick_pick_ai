from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT = PROJECT_ROOT / "runs" / "detect" / "quickpick_40_retrain" / "weights" / "last.pt"
DATA_CONFIG = PROJECT_ROOT / "data" / "quickpick_dataset" / "quickpick_40_final" / "data.yaml"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "detect"


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {CHECKPOINT}")

    if not DATA_CONFIG.is_file():
        raise FileNotFoundError(
            f"Dataset config not found: {DATA_CONFIG}\n"
            "Run 'python build_quickpick_40.py' first to create the 40-class dataset."
        )

    # Use the GPU when available, otherwise fall back to CPU.
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}")

    model = YOLO(str(CHECKPOINT))

    # Resume training
    model.train(
        data=str(DATA_CONFIG),
        epochs=20,
        imgsz=640,
        batch=4,
        device=device,
        amp=torch.cuda.is_available(),  # Mixed precision for speed & memory
        patience=10,
        workers=0,  # 0 avoids Windows multiprocessing OpenCV RAM allocation crash
        project=str(OUTPUT_DIR),
        name="quickpick_40_retrain",
        exist_ok=True,
        resume=True,  # Resume from last.pt checkpoint
        plots=True,
        save=True,
    )


if __name__ == "__main__":
    main()
