"""
utils.py — Helper utilities for Speed Bump Detection
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union
import base64
import io
from PIL import Image


# ── Supported image extensions ────────────────────────────────────────────────
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VALID_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def validate_image_file(file_path: Union[str, Path]) -> bool:
    """Check whether a file path has a valid image extension."""
    return Path(file_path).suffix.lower() in VALID_IMAGE_EXTENSIONS


def validate_video_file(file_path: Union[str, Path]) -> bool:
    """Check whether a file path has a valid video extension."""
    return Path(file_path).suffix.lower() in VALID_VIDEO_EXTENSIONS


def resize_for_display(image: np.ndarray, max_dim: int = 900) -> np.ndarray:
    """
    Resize image so its longest side is ≤ max_dim (preserving aspect ratio).
    Useful for displaying results in Streamlit without layout overflow.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def numpy_to_pil(image_bgr: np.ndarray) -> Image.Image:
    """Convert a BGR NumPy array to a PIL Image (RGB)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a BGR NumPy array."""
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_image_base64(image_bgr: np.ndarray, fmt: str = ".jpg") -> str:
    """Encode a BGR image to base64 string (for HTML embedding)."""
    success, buffer = cv2.imencode(fmt, image_bgr)
    if not success:
        raise RuntimeError("Failed to encode image.")
    b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
    mime = "image/jpeg" if fmt in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{b64}"


def format_confidence(conf: float) -> str:
    """Format a confidence float as a percentage string."""
    return f"{conf * 100:.1f}%"


def get_detection_summary(detections: list) -> dict:
    """
    Summarise a list of detection dicts from run_inference().

    Returns:
        dict with:
            total, by_class (dict), top_confidence, has_speed_bump
    """
    summary = {
        "total": len(detections),
        "by_class": {},
        "top_confidence": 0.0,
        "has_speed_bump": False,
    }

    for det in detections:
        cls = det["class_name"]
        conf = det["confidence"]

        summary["by_class"].setdefault(cls, {"count": 0, "max_conf": 0.0})
        summary["by_class"][cls]["count"] += 1
        summary["by_class"][cls]["max_conf"] = max(
            summary["by_class"][cls]["max_conf"], conf
        )

        summary["top_confidence"] = max(summary["top_confidence"], conf)
        if cls.lower() == "speed_bump":
            summary["has_speed_bump"] = True

    return summary


def create_result_banner(
    image: np.ndarray,
    has_speed_bump: bool,
    top_conf: float,
    inference_ms: float,
) -> np.ndarray:
    """
    Add a status banner at the top of the image.

    Args:
        image:           BGR annotated image.
        has_speed_bump:  Whether a speed bump was detected.
        top_conf:        Highest confidence score.
        inference_ms:    Inference time in milliseconds.

    Returns:
        Image with banner prepended.
    """
    h, w = image.shape[:2]
    banner_h = max(40, int(h * 0.07))

    if has_speed_bump:
        bg_color  = (0, 160, 70)
        text      = f"[!] SPEED BUMP DETECTED  |  {top_conf:.0%} conf  |  {inference_ms:.0f} ms"
    else:
        bg_color  = (40, 40, 50)
        text      = f"[OK] ROAD CLEAR  |  No speed bump  |  {inference_ms:.0f} ms"

    banner = np.full((banner_h, w, 3), bg_color, dtype=np.uint8)

    font_scale = banner_h / 55
    thickness  = max(1, int(font_scale * 1.8))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x = max(10, (w - tw) // 2)
    y = (banner_h + th) // 2

    cv2.putText(
        banner, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
        (255, 255, 255), thickness, cv2.LINE_AA
    )

    return np.vstack([banner, image])


def process_video_frame(
    frame: np.ndarray,
    model,
    conf_threshold: float,
    class_names: dict,
) -> np.ndarray:
    """
    Run inference on a single video frame and return annotated frame.
    Intended for video / webcam processing.
    """
    from src.inference import run_inference
    output = run_inference(model, frame, conf_threshold=conf_threshold)
    return output["annotated_image"]


def ensure_dirs():
    """Create required project directories if they don't exist."""
    for d in ["data", "models", "src"]:
        Path(d).mkdir(parents=True, exist_ok=True)
