import os
import warnings
from pathlib import Path

# Suppress HuggingFace and FutureWarning noise
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*unauthenticated.*")

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import pipeline, logging as hf_logging

hf_logging.set_verbosity_error()

from price_prediction import get_market_price, calculate_profit
from software_sorting import assign_bin


print("Loading QuickPick AI models...")

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"QuickPick model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

if torch.cuda.is_available():
    model.to("cuda")
    device = 0
    print("QuickPick using GPU:", torch.cuda.get_device_name(0))
else:
    device = -1
    print("QuickPick using CPU")


try:
    depth_pipe = pipeline(
        "depth-estimation",
        model="Intel/dpt-hybrid-midas",
        device=device
    )
    print("QuickPick AI models loaded successfully.")
except Exception as e:
    depth_pipe = None
    print(f"Warning: Depth estimation pipeline failed to load: {e}")


# ============================================================
# COLOUR ANALYSIS (Center-Sampled & Glare-Filtered)
# ============================================================

def get_color(crop):
    if crop is None or crop.size == 0:
        return "Unknown"

    h, w = crop.shape[:2]
    # Sample the inner central 60% of the produce to avoid fingers, hand, and background
    y1, y2 = int(h * 0.20), int(h * 0.80)
    x1, x2 = int(w * 0.20), int(w * 0.80)

    center_crop = crop[y1:y2, x1:x2]
    if center_crop.size == 0:
        center_crop = crop

    hsv = cv2.cvtColor(center_crop, cv2.COLOR_BGR2HSV)

    # Exclude specular glare (reflections) and deep shadows
    valid_mask = (hsv[:, :, 2] > 25) & (hsv[:, :, 2] < 245)
    if np.sum(valid_mask) > 50:
        h_val = float(np.median(hsv[:, :, 0][valid_mask]))
        s_val = float(np.median(hsv[:, :, 1][valid_mask]))
        v_val = float(np.median(hsv[:, :, 2][valid_mask]))
    else:
        h_val = float(np.median(hsv[:, :, 0]))
        s_val = float(np.median(hsv[:, :, 1]))
        v_val = float(np.median(hsv[:, :, 2]))

    # Realistic indoor lighting saturation threshold
    if s_val < 22:
        if v_val < 50:
            return "Black"
        elif v_val > 185:
            return "White"
        else:
            return "Gray"

    # Muted earthy tones: Brown / Tan / Beige (Potato, Ginger, Kiwi, Coconut)
    # Warm hue with muted saturation (22 <= S < 90) is Brown, NOT bright Orange!
    if h_val < 35 and s_val < 90:
        return "Brown"

    # Precise Hue mapping in OpenCV HSV scale (0-179)
    if h_val < 10 or h_val >= 168:
        return "Red"
    elif h_val < 25:
        return "Orange"
    elif h_val < 35:
        return "Yellow"
    elif h_val < 85:
        return "Green"
    elif h_val < 130:
        return "Blue"
    elif h_val < 168:
        return "Purple"

    return "Unknown"


# ============================================================
# SIZE ANALYSIS
# ============================================================

def get_size(area):
    if area < 15000:
        return "Small"
    elif area < 50000:
        return "Medium"
    else:
        return "Large"


# ============================================================
# SHAPE ANALYSIS (Otsu Adaptive Contouring + Aspect Ratio)
# ============================================================

def get_shape(crop, width, height):
    if height == 0 or width == 0:
        return "Round"

    aspect_ratio = width / height

    # Default shape from bounding box geometry
    if 0.80 <= aspect_ratio <= 1.20:
        base_shape = "Round"
    elif aspect_ratio > 1.30:
        return "Long"
    elif aspect_ratio < 0.72:
        return "Tall"
    else:
        base_shape = "Oval"

    # Refine with contour analysis if crop is available
    if crop is not None and crop.size > 0:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological closing to seal internal surface highlights
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            c_area = cv2.contourArea(largest)
            c_peri = cv2.arcLength(largest, True)
            if c_peri > 0 and c_area > (width * height * 0.15):
                circ = (4 * np.pi * c_area) / (c_peri ** 2)
                if circ >= 0.65 and 0.80 <= aspect_ratio <= 1.20:
                    return "Round"
                elif 0.70 <= aspect_ratio <= 1.35:
                    return "Oval"

    return base_shape


# ============================================================
# DEFECT DETECTION (Adaptive Surface Analysis)
# ============================================================

def detect_defect(crop):
    if crop is None or crop.size == 0:
        return "Low", 0.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    total_pixels = blurred.shape[0] * blurred.shape[1]
    if total_pixels == 0:
        return "Low", 0.0

    mean_val = float(np.mean(blurred))

    # Adaptive relative defect threshold
    if mean_val < 50:
        # Naturally dark produce
        dark_pixels = int(np.sum(blurred < 22))
    else:
        # Standard produce - defect is noticeably darker than the normal surface
        defect_threshold = max(30, int(mean_val * 0.50))
        dark_pixels = int(np.sum(blurred < defect_threshold))

    defect_percentage = (dark_pixels / total_pixels) * 100.0

    if defect_percentage > 15.0:
        return "High", round(defect_percentage, 1)
    elif defect_percentage > 6.0:
        return "Medium", round(defect_percentage, 1)
    else:
        return "Low", round(defect_percentage, 1)


# ============================================================
# QUALITY ANALYSIS (Based on Produce Physical Condition)
# ============================================================

def calculate_quality(
    defect_percentage,
    defect_status,
    color,
    shape
):
    # Physical quality begins at 100 points (Grade A standard)
    score = 100.0

    # Defect deductions (blemishes, bruises, spots)
    score -= min(defect_percentage * 2.0, 50.0)

    if defect_status == "Medium":
        score -= 10.0
    elif defect_status == "High":
        score -= 25.0

    # Shape deduction (unexpected/non-standard contours)
    if str(shape) not in ("Round", "Oval", "Long", "Tall"):
        score -= 10.0

    # Color freshness deduction
    if color in ("Unknown", "Dark", "Black"):
        score -= 10.0
    elif color == "Gray":
        score -= 15.0

    score = max(0.0, min(100.0, score))

    if score >= 80.0:
        grade = "A"
    elif score >= 60.0:
        grade = "B"
    else:
        grade = "C"

    return grade, round(score, 1)


# ============================================================
# PROCESS FRAME
# ============================================================

def process_frame(frame):
    global depth_pipe

    display_frame = frame.copy()
    detections = []

    # --------------------------------------------------------
    # DEPTH ANALYSIS
    # --------------------------------------------------------
    depth_image = None
    if depth_pipe is not None:
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(rgb_frame)
            depth_result = depth_pipe(pil_frame)
            depth_image = np.array(depth_result["depth"])
        except Exception as exc:
            depth_image = None
            depth_pipe = None
            print(f"Warning: depth estimation failed and has been disabled: {exc}")

    # --------------------------------------------------------
    # YOLO DETECTION
    # --------------------------------------------------------
    results = model.predict(
        frame,
        conf=0.40,
        device=device,
        verbose=False
    )

    h, w = frame.shape[:2]

    for result in results:
        boxes = result.boxes

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            # ------------------------------------------------
            # BOUNDARY CHECK
            # ------------------------------------------------
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            # ------------------------------------------------
            # CROP
            # ------------------------------------------------
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # ------------------------------------------------
            # SIZE
            # ------------------------------------------------
            width = x2 - x1
            height = y2 - y1
            area = width * height
            size = get_size(area)

            # ------------------------------------------------
            # DEPTH (Cropped to Object Bounding Box)
            # ------------------------------------------------
            if depth_image is not None:
                depth_crop = depth_image[y1:y2, x1:x2]
                if depth_crop.size > 0:
                    depth_val = float(np.mean(depth_crop))
                else:
                    depth_val = float(np.mean(depth_image))
            else:
                depth_val = 0.0

            # ------------------------------------------------
            # COLOUR (Center-sampled)
            # ------------------------------------------------
            color = get_color(crop)

            # ------------------------------------------------
            # SHAPE (Adaptive contour + geometry)
            # ------------------------------------------------
            shape = get_shape(crop, width, height)

            # ------------------------------------------------
            # DEFECT
            # ------------------------------------------------
            defect, defect_percentage = detect_defect(crop)

            # ------------------------------------------------
            # COLOR & SHAPE SANITY CHECK (RULE-BASED CORRECTION)
            # ------------------------------------------------
            # 1. Purple produce: Apples/Pears/Tomatoes are NEVER purple -> Onion
            if color == "Purple" and class_name in ["Pear", "Apple", "Tomato", "Potato"]:
                class_name = "Onion"

            # 2. Brown earthy produce: Potatoes (tan/brown skin, round/oval)
            elif color == "Brown" and class_name in ["Apple", "Pear", "Tomato", "Melon", "Orange", "Pumpkin"]:
                class_name = "Potato"

            # 2. Elongated orange produce: Carrots (Long/Tall or aspect ratio > 1.22)
            elif color == "Orange" and (shape in ["Long", "Tall"] or height > 1.22 * width or width > 1.22 * height) and class_name in ["Pear", "Apple", "Potato"]:
                class_name = "Carrot"

            # 3. Pears and Eggplants are NEVER Red in nature -> correct to Apple
            elif color == "Red" and class_name in ["Pear", "EggPlant"]:
                class_name = "Apple"

            # 4. Pears and Eggplants are NEVER Orange in nature -> correct to Tomato
            elif color == "Orange" and shape in ["Round", "Oval"] and class_name in ["Pear", "EggPlant"]:
                class_name = "Tomato"

            # ------------------------------------------------
            # QUALITY (Physical produce attributes)
            # ------------------------------------------------
            quality, score = calculate_quality(
                defect_percentage,
                defect,
                color,
                shape
            )

            # ------------------------------------------------
            # MARKET PRICE & PROFIT (Grade-adjusted)
            # ------------------------------------------------
            market_price = get_market_price(class_name, grade=quality)
            base_cost = round(get_market_price(class_name, grade="A") * 0.60, 1)
            profit = calculate_profit(market_price, base_cost)

            # ------------------------------------------------
            # SOFTWARE SORTING
            # ------------------------------------------------
            bin_name = assign_bin(quality)

            # ------------------------------------------------
            # DRAW BOUNDING BOX
            # ------------------------------------------------
            box_color = (0, 255, 0) if quality == "A" else ((0, 215, 255) if quality == "B" else (0, 0, 255))
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)

            # ------------------------------------------------
            # DISPLAY INFORMATION
            # ------------------------------------------------
            label = f"{class_name} {confidence:.2f}"
            label_y = max(20, y1 - 10)
            cv2.putText(
                display_frame,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2
            )

            info_lines = [
                f"Quality: {quality} ({score:.0f}/100)",
                f"Colour: {color}",
                f"Size: {size}",
                f"Shape: {shape}",
                f"Defect: {defect} ({defect_percentage:.1f}%)",
                f"Depth: {depth_val:.1f}",
                f"Price: Rs.{market_price}",
                f"Profit: Rs.{profit:.1f}",
                f"Bin: {bin_name}"
            ]

            # Place info lines below bounding box if space permits, else inside
            start_y = y2 + 18 if (y2 + len(info_lines) * 16) < h else max(35, y1 + 20)
            text_y = start_y

            for line in info_lines:
                if text_y < h - 5:
                    cv2.putText(
                        display_frame,
                        line,
                        (x1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (255, 255, 255),
                        1
                    )
                    text_y += 15

            # ------------------------------------------------
            # SAVE DETECTION
            # ------------------------------------------------
            detections.append({
                "product": class_name,
                "confidence": confidence,
                "colour": color,
                "size": size,
                "shape": shape,
                "depth": depth_val,
                "defect": defect,
                "defect_percentage": defect_percentage,
                "quality": quality,
                "score": score,
                "market_price": market_price,
                "profit": profit,
                "bin": bin_name,
                # Normalised bounding box [x, y, w, h] in 0..1 image space.
                "box": [x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h],
            })

    return display_frame, detections