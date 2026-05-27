"""
inference.py — Speed Bump Detection Inference Pipeline
Runs on CPU locally (Mac). Uses trained YOLOv8 best.pt weights.
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from typing import Optional
import time

# ── Colour palette per class ─────────────────────────────────────────────────
CLASS_COLORS = {
    "speed_bump":    (0, 220, 100),   # vivid green
    "no_speed_bump": (220, 60, 60),   # red-ish
}
DEFAULT_COLOR = (200, 200, 200)


def load_model(model_path: str = "models/best.pt") -> YOLO:
    """
    Load the YOLOv8 model from disk.

    Args:
        model_path: Path to best.pt (relative or absolute).

    Returns:
        Loaded YOLO model instance.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at '{model_path}'.\n"
            "Please:\n"
            "  1. Run train_colab.ipynb in Google Colab\n"
            "  2. Download best.pt\n"
            "  3. Place it in speed_bump_detection/models/best.pt"
        )

    model = YOLO(str(path))
    # Force CPU for Mac local inference
    model.to("cpu")
    return model


def preprocess_image(image: np.ndarray, target_size: int = 800) -> np.ndarray:
    """
    Resize image to model input size while preserving aspect ratio.
    YOLOv8 handles this internally, but we expose it for diagnostics.
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized


def run_inference(
    model: YOLO,
    image: np.ndarray,
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.45,
) -> dict:
    """
    Run object detection on a single image (BGR NumPy array).

    Args:
        model:          Loaded YOLO model.
        image:          Input image as BGR NumPy array.
        conf_threshold: Minimum confidence to show a detection.
        iou_threshold:  NMS IoU threshold.

    Returns:
        dict with keys:
            - 'annotated_image': BGR image with boxes drawn
            - 'detections':      list of detection dicts
            - 'inference_time_ms': float
            - 'has_speed_bump':  bool
    """
    t_start = time.perf_counter()

    results = model.predict(
        source=image,
        conf=conf_threshold,
        imgsz=640,
        iou=iou_threshold,
        device="cpu",
        verbose=False,
        stream=False,
    )

    t_end = time.perf_counter()
    inference_ms = (t_end - t_start) * 1000

    result = results[0]
    annotated = draw_detections(image.copy(), result, model.names)

    detections = []
    has_speed_bump = False

    if result.boxes is not None and len(result.boxes):
        for box in result.boxes:
            cls_id = int(box.cls.item())
            cls_name = model.names[cls_id]
            conf = float(box.conf.item())
            xyxy = box.xyxy[0].cpu().numpy().astype(int)

            detections.append({
                "class_id":   cls_id,
                "class_name": cls_name,
                "confidence": conf,
                "bbox": {
                    "x1": int(xyxy[0]),
                    "y1": int(xyxy[1]),
                    "x2": int(xyxy[2]),
                    "y2": int(xyxy[3]),
                },
            })

            if "speed" in cls_name.lower():
                has_speed_bump = True

    return {
        "annotated_image":   annotated,
        "detections":        detections,
        "inference_time_ms": inference_ms,
        "has_speed_bump":    has_speed_bump,
    }


def draw_detections(
        image: np.ndarray,
        result,
        class_names: dict,
) -> np.ndarray:
    """
    Draw bounding boxes, labels, and confidence scores on the image.
    Automatically scales font sizes and perfectly aligns labels without overlap.
    """
    if result.boxes is None or len(result.boxes) == 0:
        # Overlay "No Detection" watermark
        return _overlay_no_detection(image)

    h, w = image.shape[:2]

    # 1. Dynamic scaling based on image resolution
    font_scale = max(0.4, min(w, h) / 1400.0)
    thickness = max(1, int(font_scale * 2))

    # Calculate box stroke thickness to avoid overlapping the lines
    box_thickness = max(2, int(min(w, h) / 400.0))
    half_thick = box_thickness // 2

    for box in result.boxes:
        cls_id = int(box.cls.item())
        cls_name = class_names[cls_id]
        conf = float(box.conf.item())
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = xyxy

        # Force the correct colors even if the model uses spaces instead of underscores
        if "speed" in cls_name.lower():
            color = (0, 220, 100)  # Vivid green
        else:
            color = (220, 60, 60)  # Red

        # ── Box ──────────────────────────────────────────────
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=box_thickness)

        # ── Label setup ──────────────────────────────────────
        label = f"{cls_name} {conf:.0%}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        # 2. Perfect Alignment Padding
        pad_y = 6  # Vertical padding inside label
        pad_x = 8  # Horizontal padding inside label

        # If there's enough space ABOVE the bounding box line
        if y1 - th - baseline - pad_y > 0:
            bg_y2 = y1 - half_thick  # Bottom edge of label sits exactly on top edge of box line
            bg_y1 = bg_y2 - th - baseline - pad_y  # Top edge of label
            text_y = bg_y2 - baseline - (pad_y // 2)  # Text baseline
        else:
            # Not enough space above, put it INSIDE the box, flush with the bottom of the top line
            bg_y1 = y1 + half_thick
            bg_y2 = bg_y1 + th + baseline + pad_y
            text_y = bg_y1 + th + (pad_y // 2)

        # ── Label background ─────────────────────────────────
        cv2.rectangle(
            image,
            (x1 - half_thick, bg_y1),  # Start flush with the outer left edge of the bounding box
            (x1 + tw + pad_x, bg_y2),
            color,
            cv2.FILLED,
        )

        # ── Label text ───────────────────────────────────────
        text_color = (10, 10, 10)  # Dark text for readability
        cv2.putText(
            image, label,
            (x1 - half_thick + (pad_x // 2), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, text_color, thickness,
            cv2.LINE_AA,
        )

    return image

def _overlay_no_detection(image: np.ndarray) -> np.ndarray:
    """Add a subtle 'No Speed Bump Detected' watermark."""
    overlay = image.copy()
    h, w = image.shape[:2]
    text = "No Speed Bump Detected"
    font_scale = min(w, h) / 600
    thickness = max(1, int(font_scale * 2))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x = (w - tw) // 2
    y = h - 30

    # Shadow
    cv2.putText(overlay, text, (x + 2, y + 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    # Text
    cv2.putText(overlay, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (160, 160, 160), thickness, cv2.LINE_AA)
    return overlay


def image_from_bytes(file_bytes: bytes) -> np.ndarray:
    """Convert raw uploaded bytes to BGR NumPy array."""
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Please upload a valid JPG or PNG file.")
    return img


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR (OpenCV) to RGB (Pillow / Streamlit)."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
