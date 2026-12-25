import atexit
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def get_color(crop):
    if crop is None or crop.size == 0:
        return "Unknown"

    h, w = crop.shape[:2]
    y1, y2 = int(h * 0.20), int(h * 0.80)
    x1, x2 = int(w * 0.20), int(w * 0.80) 

    center_crop = crop[y1:y2, x1:x2]
    if center_crop.size == 0:
        center_crop = crop

    hsv = cv2.cvtColor(center_crop, cv2.COLOR_BGR2HSV)

    valid_mask = (hsv[:, :, 2] > 25) & (hsv[:, :, 2] < 245)
    if np.sum(valid_mask) > 50:
        h_val = float(np.median(hsv[:, :, 0][valid_mask]))
        s_val = float(np.median(hsv[:, :, 1][valid_mask]))
        v_val = float(np.median(hsv[:, :, 2][valid_mask]))
    else:
        h_val = float(np.median(hsv[:, :, 0]))
        s_val = float(np.median(hsv[:, :, 1]))
        v_val = float(np.median(hsv[:, :, 2]))

    if s_val < 22:
        if v_val < 50:
            return "Black"
        elif v_val > 185:
            return "White"
        else:
            return "Gray"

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


def get_size(area):
    if area < 15000:
        return "Small"
    elif area < 35000:
        return "Medium"
    else:
        return "Large"


def get_shape(width, height, circularity):
    aspect_ratio = width / height if height != 0 else 0

    if circularity >= 0.80 and 0.85 <= aspect_ratio <= 1.15:
        return "Round"

    elif 0.70 <= aspect_ratio <= 1.30:
        return "Oval"

    elif aspect_ratio > 1.30 or aspect_ratio < 0.70:
        return "Long"

    else:
        return "Irregular"


def main():
    model_path = Path(__file__).resolve().parent / "models" / "best.pt"
    model = YOLO(str(model_path))

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("ERROR: Camera could not be opened.")
        camera.release()
        raise SystemExit(1)


    def cleanup_camera():
        camera.release()
        cv2.destroyAllWindows()


    atexit.register(cleanup_camera)

    print("YOLO + Colour + Size + Shape Analysis started.")
    print("Press Q to exit.")

    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Could not read camera frame.")
            break

        frame = cv2.flip(frame, 1)

        results = model(frame, conf=0.5)

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)

                width = x2 - x1
                height = y2 - y1
                area = width * height

                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                color = get_color(crop)
                size = get_size(area)

                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

                blur = cv2.GaussianBlur(
                    gray,
                    (5, 5),
                    0
                )

                _, threshold = cv2.threshold(
                    blur,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

                contours, _ = cv2.findContours(
                    threshold,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                circularity = 0

                if contours:

                    largest_contour = max(
                        contours,
                        key=cv2.contourArea
                    )

                    contour_area = cv2.contourArea(
                        largest_contour
                    )

                    perimeter = cv2.arcLength(
                        largest_contour,
                        True
                    )

                    if perimeter > 0:
                        circularity = (
                            4 * np.pi * contour_area
                        ) / (perimeter * perimeter)

                    cv2.drawContours(
                        frame,
                        [
                            largest_contour + np.array(
                                [x1, y1]
                            )
                        ],
                        -1,
                        (255, 0, 255),
                        2
                    )

                aspect_ratio = (
                    width / height
                    if height != 0
                    else 0
                )

                shape = get_shape(
                    width,
                    height,
                    circularity
                )

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
                if class_name == "Apple" and confidence < 0.70 and color == "Purple":
                    class_name = "Onion"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"{class_name} {confidence:.2f}",
                    (x1, max(y1 - 90, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Colour: {color}",
                    (x1, max(y1 - 65, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Size: {size}",
                    (x1, max(y1 - 40, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Shape: {shape}",
                    (x1, max(y1 - 15, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Aspect: {aspect_ratio:.2f}",
                    (x1, y2 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Circularity: {circularity:.2f}",
                    (x1, y2 + 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

        cv2.putText(
            frame,
            "SMART PRODUCE AI - SHAPE ANALYSIS",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Smart Produce AI",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cleanup_camera()


if __name__ == "__main__":
    main()