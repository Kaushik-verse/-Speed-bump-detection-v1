"""
app.py — Speed Bump Detection for ADAS
Flask Web Application  |  CPU Inference

Run:
    python app.py
"""

import sys
import os
import uuid
import base64
import threading
from pathlib import Path

# ensure `src` is importable regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, jsonify,
    send_from_directory, url_for
)

from src.inference import load_model, run_inference, image_from_bytes
from src.utils import (
    resize_for_display,
    get_detection_summary,
    create_result_banner,
    format_confidence,
    VALID_IMAGE_EXTENSIONS,
    VALID_VIDEO_EXTENSIONS,
)
from src.video_processor import process_video

# ─────────────────────────────────────────────────────────────────────────────
# FLASK SETUP
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

BASE_DIR    = Path(__file__).parent
UPLOAD_DIR  = BASE_DIR / "uploads"
OUTPUT_DIR  = BASE_DIR / "outputs"
MODEL_PATH  = str(BASE_DIR / "models" / "best.pt")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL (lazy-loaded, cached globally)
# ─────────────────────────────────────────────────────────────────────────────
_model = None
_model_lock = threading.Lock()


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = load_model(MODEL_PATH)
    return _model


def model_ready() -> bool:
    return Path(MODEL_PATH).exists()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def bgr_to_base64(image_bgr: np.ndarray, fmt: str = ".jpg") -> str:
    """Encode a BGR image to base64 data-URI."""
    success, buffer = cv2.imencode(fmt, image_bgr)
    if not success:
        raise RuntimeError("Failed to encode image.")
    b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
    mime = "image/jpeg" if fmt in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{b64}"


def unique_filename(original: str, prefix: str = "") -> str:
    suffix = Path(original).suffix.lower()
    return f"{prefix}{uuid.uuid4().hex}{suffix}"


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", model_ready=model_ready())


@app.route("/api/detect/image", methods=["POST"])
def detect_image():
    """
    POST /api/detect/image
    Form field: file  (image)
    Optional fields: conf (float), iou (float)

    Returns JSON:
        {
          "success": bool,
          "annotated_image": "data:image/jpeg;base64,...",
          "has_speed_bump": bool,
          "inference_time_ms": float,
          "summary": { total, by_class, top_confidence, has_speed_bump }
          "error": str | null
        }
    """
    if not model_ready():
        return jsonify(success=False, error="Model file not found. Please add models/best.pt"), 503

    if "file" not in request.files:
        return jsonify(success=False, error="No file uploaded."), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify(success=False, error="Empty filename."), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in VALID_IMAGE_EXTENSIONS:
        return jsonify(success=False, error=f"Unsupported image type: {ext}"), 415

    conf = float(request.form.get("conf", 0.40))
    iou  = float(request.form.get("iou",  0.45))

    try:
        file_bytes = file.read()
        image_bgr  = image_from_bytes(file_bytes)
    except Exception as e:
        return jsonify(success=False, error=f"Could not decode image: {e}"), 400

    try:
        model  = get_model()
        result = run_inference(model, image_bgr, conf_threshold=conf, iou_threshold=iou)
    except Exception as e:
        return jsonify(success=False, error=f"Inference error: {e}"), 500

    ann     = result["annotated_image"]
    inf_ms  = result["inference_time_ms"]
    has_bump= result["has_speed_bump"]
    summary = get_detection_summary(result["detections"])

    ann_with_banner = create_result_banner(ann, has_bump, summary["top_confidence"], inf_ms)
    ann_display     = resize_for_display(ann_with_banner, max_dim=900)
    b64_image       = bgr_to_base64(ann_display)

    return jsonify(
        success          = True,
        annotated_image  = b64_image,
        has_speed_bump   = has_bump,
        inference_time_ms= round(inf_ms, 1),
        summary          = {
            "total":          summary["total"],
            "top_confidence": round(summary["top_confidence"] * 100, 1),
            "has_speed_bump": summary["has_speed_bump"],
            "by_class": {
                cls: {
                    "count":    v["count"],
                    "max_conf": round(v["max_conf"] * 100, 1),
                }
                for cls, v in summary["by_class"].items()
            },
        },
        error=None,
    )


@app.route("/api/detect/video", methods=["POST"])
def detect_video():
    """
    POST /api/detect/video
    Form field: file  (video)
    Optional fields: conf, iou, skip

    Returns JSON:
        {
          "success": bool,
          "video_url": "/outputs/<filename>",
          "stats": { ... },
          "error": null
        }
    """
    if not model_ready():
        return jsonify(success=False, error="Model file not found. Please add models/best.pt"), 503

    if "file" not in request.files:
        return jsonify(success=False, error="No file uploaded."), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify(success=False, error="Empty filename."), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in VALID_VIDEO_EXTENSIONS:
        return jsonify(success=False, error=f"Unsupported video type: {ext}"), 415

    conf = float(request.form.get("conf", 0.40))
    iou  = float(request.form.get("iou",  0.45))
    skip = int(request.form.get("skip", 1))

    # Save uploaded video temporarily
    in_filename  = unique_filename(file.filename, prefix="in_")
    out_filename = "out_" + in_filename.replace(ext, ".mp4")
    in_path      = str(UPLOAD_DIR / in_filename)
    out_path     = str(OUTPUT_DIR / out_filename)

    try:
        file.save(in_path)
    except Exception as e:
        return jsonify(success=False, error=f"Could not save upload: {e}"), 500

    try:
        stats = process_video(
            input_path  = in_path,
            output_path = out_path,
            model_path  = MODEL_PATH,
            conf        = conf,
            iou         = iou,
            skip        = skip,
            show        = False,
        )
    except Exception as e:
        return jsonify(success=False, error=f"Video processing error: {e}"), 500
    finally:
        # Clean up upload
        try:
            os.unlink(in_path)
        except OSError:
            pass

    return jsonify(
        success   = True,
        video_url = url_for("serve_output", filename=out_filename),
        stats     = {
            "total_frames":     stats.get("total_frames", 0),
            "processed_frames": stats.get("processed_frames", 0),
            "bump_frames":      stats.get("bump_frames", 0),
            "bump_pct":         round(stats.get("bump_pct", 0), 1),
            "avg_inf_ms":       round(stats.get("avg_inf_ms", 0), 1),
            "elapsed_s":        round(stats.get("elapsed_s", 0), 1),
        },
        error=None,
    )


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    """Serve processed output videos."""
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/api/model/status")
def model_status():
    return jsonify(ready=model_ready(), path=MODEL_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Speed Bump Detection — Flask API")
    print(f"  Model : {MODEL_PATH}")
    print(f"  Model ready: {model_ready()}")
    print(f"  http://127.0.0.1:5002")
    print("=" * 55 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5002, threaded=True)

# """
# app.py — Speed Bump Detection for ADAS
# Streamlit Web Application  |  Local Mac CPU Inference
#
# Tabs:
#   1. Image  — upload a single image and detect
#   2. Video  — upload a video and process sampled frames
#   3. Webcam — snapshot from webcam via st.camera_input
#
# Run:
#     streamlit run app.py
# """
#
# import sys
# import os
# import tempfile
# from pathlib import Path
#
# # ensure `src` is importable regardless of working directory
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#
# import cv2
# import numpy as np
# import streamlit as st
#
# from src.inference import load_model, run_inference, image_from_bytes, bgr_to_rgb
# from src.utils import (
#     resize_for_display,
#     get_detection_summary,
#     create_result_banner,
#     format_confidence,
#     VALID_IMAGE_EXTENSIONS,
#     VALID_VIDEO_EXTENSIONS,
# )
#
# # ─────────────────────────────────────────────────────────────────────────────
# # PAGE CONFIG
# # ─────────────────────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="Speed Bump Detection | ADAS",
#     page_icon="🚦",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )
#
# # ─────────────────────────────────────────────────────────────────────────────
# # CSS
# # ─────────────────────────────────────────────────────────────────────────────
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=JetBrains+Mono:wght@400;600&display=swap');
#
# html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
# .stApp { background: #0a0c10; color: #e8eaf0; }
# [data-testid="stSidebar"] { background: #0d0f14; border-right: 1px solid #1a1e2e; }
#
# .hero { text-align:center; padding:2.2rem 1rem 1.2rem;
#         border-bottom:1px solid #1a1e2e; margin-bottom:1.8rem; }
# .hero-title {
#     font-size:2.6rem; font-weight:800;
#     background:linear-gradient(135deg,#00e676 0%,#00bcd4 55%,#7c4dff 100%);
#     -webkit-background-clip:text; -webkit-text-fill-color:transparent;
#     background-clip:text; margin:0; letter-spacing:-0.5px;
# }
# .hero-sub { font-size:.82rem; color:#4a5068; margin-top:.45rem;
#             font-family:'JetBrains Mono',monospace;
#             letter-spacing:2.5px; text-transform:uppercase; }
#
# .card { background:#10131c; border:1px solid #1a1e2e;
#         border-radius:12px; padding:1.2rem 1.4rem; margin-bottom:.9rem; }
# .card-label { font-size:.65rem; font-family:'JetBrains Mono',monospace;
#               color:#3a4060; text-transform:uppercase;
#               letter-spacing:2px; margin-bottom:.5rem; }
#
# .badge-bump { background:linear-gradient(135deg,#b71c1c,#e53935);
#               color:#fff; padding:.55rem 1.3rem; border-radius:50px;
#               font-weight:700; font-size:1rem; display:inline-block; }
# .badge-clear { background:#1a1e2e; color:#5a6888; padding:.55rem 1.3rem;
#                border-radius:50px; font-weight:600; font-size:1rem;
#                display:inline-block; border:1px solid #252a3e; }
#
# .mrow { display:flex; gap:.7rem; margin:.9rem 0; }
# .mtile { flex:1; background:#0d0f14; border:1px solid #1a1e2e;
#          border-radius:10px; padding:.8rem; text-align:center; }
# .mval { font-size:1.5rem; font-weight:800;
#         font-family:'JetBrains Mono',monospace; color:#00e676; }
# .mval.red   { color:#ef5350; }
# .mval.cyan  { color:#00bcd4; }
# .mlbl { font-size:.6rem; color:#2e3450; text-transform:uppercase;
#         letter-spacing:1.5px; margin-top:.2rem;
#         font-family:'JetBrains Mono',monospace; }
#
# .det-row { display:flex; align-items:center; gap:.7rem; background:#0d0f14;
#            border:1px solid #1a1e2e; border-radius:8px;
#            padding:.5rem .9rem; margin:.3rem 0;
#            font-family:'JetBrains Mono',monospace; font-size:.82rem; }
# .det-dot { width:10px; height:10px; border-radius:50%; flex-shrink:0; }
# .det-dot.bump  { background:#ef5350; }
# .det-dot.clear { background:#00e676; }
#
# [data-testid="stFileUploader"] {
#     border:2px dashed #1a1e2e !important;
#     border-radius:12px !important; background:#0d0f14 !important;
# }
# [data-testid="stFileUploader"]:hover { border-color:#00e676 !important; }
#
# div.stButton > button {
#     background:linear-gradient(135deg,#00c853,#00e676);
#     color:#001a08; border:none; border-radius:8px;
#     font-family:'Syne',sans-serif; font-weight:700;
#     font-size:.95rem; padding:.65rem 1.8rem; width:100%;
#     transition:opacity .15s, transform .1s;
# }
# div.stButton > button:hover  { opacity:.85; transform:translateY(-1px); }
# div.stButton > button:active { transform:translateY(0); }
# div.stButton > button:disabled { background:#1a1e2e !important; color:#3a4060 !important; }
#
# [data-testid="stTabs"] [data-baseweb="tab-list"] {
#     background:#0d0f14; border-radius:10px; padding:.3rem;
#     border:1px solid #1a1e2e; gap:.3rem;
# }
# [data-testid="stTabs"] [data-baseweb="tab"] {
#     background:transparent; color:#4a5068; border-radius:7px;
#     font-family:'Syne',sans-serif; font-weight:600; padding:.45rem 1.2rem;
# }
# [data-testid="stTabs"] [aria-selected="true"] {
#     background:#00e676 !important; color:#001a08 !important;
# }
# [data-testid="stAlert"] {
#     background:#0d1014 !important; border-radius:10px !important;
#     border:1px solid #1a2e1a !important;
# }
# ::-webkit-scrollbar { width:5px; }
# ::-webkit-scrollbar-track { background:#0a0c10; }
# ::-webkit-scrollbar-thumb { background:#1a1e2e; border-radius:3px; }
# </style>
# """, unsafe_allow_html=True)
#
#
# # ─────────────────────────────────────────────────────────────────────────────
# # HELPERS
# # ─────────────────────────────────────────────────────────────────────────────
#
# @st.cache_resource(show_spinner=False)
# def get_model(model_path: str):
#     return load_model(model_path)
#
#
# def render_stats(summary: dict, inf_ms: float):
#     """Render metric tiles + per-class rows."""
#     n     = summary["total"]
#     top_c = summary["top_confidence"]
#     bump = summary["total"] > 0
#
#     badge_html = (
#         '<div class="badge-bump">! SPEED BUMP DETECTED</div>'
#         if bump else
#         '<div class="badge-clear">OK ROAD CLEAR</div>'
#     )
#     st.markdown(badge_html, unsafe_allow_html=True)
#     st.markdown("")
#
#     val_cls = "red" if bump else "cyan"
#     st.markdown(f"""
# <div class="mrow">
#   <div class="mtile">
#     <div class="mval {val_cls}">{n}</div>
#     <div class="mlbl">Detections</div>
#   </div>
#   <div class="mtile">
#     <div class="mval {val_cls}">{format_confidence(top_c)}</div>
#     <div class="mlbl">Top Conf</div>
#   </div>
#   <div class="mtile">
#     <div class="mval cyan">{inf_ms:.0f} ms</div>
#     <div class="mlbl">Inference</div>
#   </div>
# </div>
# """, unsafe_allow_html=True)
#
#     if summary["by_class"]:
#         st.markdown("**By class:**")
#         for cls_name, s in summary["by_class"].items():
#             is_bump = cls_name.lower() == "speed_bump"
#             dot_cls = "bump" if is_bump else "clear"
#             st.markdown(
#                 f'<div class="det-row">'
#                 f'<div class="det-dot {dot_cls}"></div>'
#                 f'<span style="flex:1;color:#c8cde0">{cls_name}</span>'
#                 f'<span style="color:#4a5068">{s["count"]}x</span>'
#                 f'<span style="color:#00e676;margin-left:.5rem">'
#                 f'{format_confidence(s["max_conf"])}</span>'
#                 f'</div>',
#                 unsafe_allow_html=True,
#             )
#
#
# def adas_advisory(has_bump: bool):
#     if has_bump:
#         st.error(
#             "ADAS Advisory: Speed bump detected ahead. "
#             "Recommend reducing vehicle speed and activating comfort suspension mode."
#         )
#     else:
#         st.info("ADAS Advisory: No speed bump detected — road appears clear.")
#
#
# def empty_state(icon: str, line1: str, line2: str):
#     st.markdown(f"""
# <div style="text-align:center;padding:3.5rem 2rem;
#             border:2px dashed #1a1e2e;border-radius:14px;margin:1.5rem 0;">
#   <div style="font-size:3rem;margin-bottom:.8rem">{icon}</div>
#   <p style="color:#3a4060;font-weight:600;font-size:1.05rem;">{line1}</p>
#   <p style="color:#252a3e;font-family:monospace;font-size:.78rem;">{line2}</p>
# </div>
# """, unsafe_allow_html=True)
#
#
# MODEL_MISSING_MSG = (
#     "Model not found. "
#     "Run `train_colab.ipynb` in Google Colab, download `best.pt`, "
#     "place it at `models/best.pt`, then restart this app."
# )
#
# # ─────────────────────────────────────────────────────────────────────────────
# # SIDEBAR
# # ─────────────────────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown("### Settings")
#
#     MODEL_PATH = st.text_input(
#         "Model weights path",
#         value="models/best.pt",
#         help="Relative or absolute path to best.pt",
#     )
#     conf_threshold = st.slider("Confidence threshold", 0.10, 0.95, 0.40, 0.05)
#     iou_threshold  = st.slider("NMS IoU threshold",    0.10, 0.90, 0.45, 0.05)
#     show_banner    = st.toggle("Status banner on output", value=True)
#     show_orig      = st.toggle("Show original image",     value=True)
#
#     st.divider()
#     st.markdown("### Video Settings")
#     frame_skip = st.slider("Process every N frames", 1, 10, 2)
#     max_frames = st.slider("Max frames to process",  30, 300, 100)
#
#     st.divider()
#     st.markdown(
#         "**Model:** YOLOv8n  \n"
#         "**Classes:** `speed_bump` / `no_speed_bump`  \n"
#         "**Device:** CPU (Mac-optimised)  \n\n"
#         "_Train with `train_colab.ipynb` on Google Colab (free T4 GPU)_"
#     )
#     st.markdown(
#         "<p style='font-size:.65rem;color:#1e2340;font-family:monospace'>"
#         "ADAS Speed Bump Detector v1.1</p>",
#         unsafe_allow_html=True,
#     )
#
# # ─────────────────────────────────────────────────────────────────────────────
# # HERO
# # ─────────────────────────────────────────────────────────────────────────────
# st.markdown("""
# <div class="hero">
#   <div class="hero-title">Speed Bump Detection</div>
#   <div class="hero-sub">Advanced Driver Assistance System · YOLOv8 · CPU Inference</div>
# </div>
# """, unsafe_allow_html=True)
#
# # ─────────────────────────────────────────────────────────────────────────────
# # MODEL LOAD
# # ─────────────────────────────────────────────────────────────────────────────
# model_ready = False
# model       = None
#
# if not Path(MODEL_PATH).exists():
#     st.warning(
#         f"Model not found at `{MODEL_PATH}`.  \n"
#         "**To get the model:**  \n"
#         "1. Open `train_colab.ipynb` in Google Colab  \n"
#         "2. Set Runtime to T4 GPU  \n"
#         "3. Get a free API key at roboflow.com  \n"
#         "4. Run all cells → download `best.pt`  \n"
#         "5. Place in `models/best.pt` → restart app"
#     )
# else:
#     with st.spinner("Loading YOLOv8 model on CPU..."):
#         try:
#             model       = get_model(MODEL_PATH)
#             model_ready = True
#             st.success(f"Model ready — `{MODEL_PATH}`")
#         except Exception as exc:
#             st.error(f"Could not load model: {exc}")
#
# # ─────────────────────────────────────────────────────────────────────────────
# # TABS
# # ─────────────────────────────────────────────────────────────────────────────
# tab_image, tab_video, tab_webcam = st.tabs([
#     "📷  Image",
#     "🎬  Video",
#     "📸  Webcam",
# ])
#
# # ══════════════════════════════════════════════════════════════════════════════
# # IMAGE TAB
# # ══════════════════════════════════════════════════════════════════════════════
# with tab_image:
#     st.markdown("#### Upload a road image")
#
#     uploaded = st.file_uploader(
#         "Drop image here — JPG · PNG · BMP · WEBP · TIFF",
#         type=[e.lstrip(".") for e in VALID_IMAGE_EXTENSIONS],
#         key="img_uploader",
#         label_visibility="collapsed",
#     )
#
#     if uploaded is None:
#         empty_state("📷", "Drop a road image here to detect speed bumps",
#                     "JPG · PNG · BMP · WEBP · TIFF")
#     else:
#         file_bytes = uploaded.read()
#
#         # Guard: empty file
#         if len(file_bytes) == 0:
#             st.error("The uploaded file is empty.")
#             st.stop()
#
#         # Guard: decode
#         try:
#             img_bgr = image_from_bytes(file_bytes)
#         except ValueError as e:
#             st.error(str(e))
#             st.stop()
#
#         img_rgb = bgr_to_rgb(img_bgr)
#         h, w    = img_bgr.shape[:2]
#
#         st.markdown(f"""
# <div class="card">
#   <div class="card-label">File Info</div>
#   <span style="font-family:monospace;font-size:.82rem;color:#6a7a9a">
#     {uploaded.name} &nbsp;&middot;&nbsp; {w}&times;{h} px
#     &nbsp;&middot;&nbsp; {len(file_bytes)/1024:.1f} KB
#   </span>
# </div>
# """, unsafe_allow_html=True)
#
#         if show_orig:
#             st.markdown('<div class="card-label">Original Image</div>',
#                         unsafe_allow_html=True)
#             st.image(resize_for_display(img_rgb, 720), use_container_width=True)
#
#         st.divider()
#
#         detect_btn = st.button(
#             "Detect Speed Bump",
#             disabled=not model_ready,
#             key="img_detect",
#         )
#
#         if detect_btn:
#             with st.spinner("Running inference on CPU..."):
#                 try:
#                     out = run_inference(model, img_bgr, conf_threshold, iou_threshold)
#                 except Exception as e:
#                     st.error(f"Inference error: {e}")
#                     st.stop()
#
#             ann      = out["annotated_image"]
#             dets     = out["detections"]
#             inf_ms   = out["inference_time_ms"]
#             has_bump = out["has_speed_bump"]
#             summary  = get_detection_summary(dets)
#
#             if show_banner:
#                 ann = create_result_banner(ann, has_bump,
#                                            summary["top_confidence"], inf_ms)
#             ann_rgb = bgr_to_rgb(ann)
#
#             col_img, col_stats = st.columns([1.65, 1])
#
#             with col_img:
#                 st.markdown('<div class="card-label">Detection Result</div>',
#                             unsafe_allow_html=True)
#                 st.image(resize_for_display(ann_rgb, 860), use_container_width=True)
#
#             with col_stats:
#                 st.markdown("#### Summary")
#                 render_stats(summary, inf_ms)
#
#                 if dets:
#                     st.markdown("**All detections:**")
#                     rows = []
#                     for i, d in enumerate(dets, 1):
#                         b = d["bbox"]
#                         rows.append({
#                             "#":     i,
#                             "Class": d["class_name"],
#                             "Conf":  f'{d["confidence"]:.1%}',
#                             "x1": b["x1"], "y1": b["y1"],
#                             "x2": b["x2"], "y2": b["y2"],
#                         })
#                     st.dataframe(rows, use_container_width=True, hide_index=True)
#                 else:
#                     st.info("No detections above threshold. Try lowering the slider.")
#
#             st.divider()
#             adas_advisory(has_bump)
#             st.caption(f"Inference: {inf_ms:.1f} ms on CPU")
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # VIDEO TAB
# # ══════════════════════════════════════════════════════════════════════════════
# with tab_video:
#     st.markdown("#### Upload a road video")
#     st.caption(
#         "Frames are sampled every N frames (set in sidebar). "
#         "Results shown as an annotated frame grid."
#     )
#
#     vid_file = st.file_uploader(
#         "Drop video here — MP4 · AVI · MOV · MKV",
#         type=[e.lstrip(".") for e in VALID_VIDEO_EXTENSIONS],
#         key="vid_uploader",
#         label_visibility="collapsed",
#     )
#
#     if vid_file is None:
#         empty_state("🎬", "Drop a road video here to process it",
#                     "MP4 · AVI · MOV · MKV · WEBM")
#     elif not model_ready:
#         st.warning(MODEL_MISSING_MSG)
#     else:
#         suffix = Path(vid_file.name).suffix.lower()
#
#         # Write to temp file — OpenCV needs a path, not a buffer
#         with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
#             tmp.write(vid_file.read())
#             tmp_path = tmp.name
#
#         cap = cv2.VideoCapture(tmp_path)
#
#         if not cap.isOpened():
#             st.error("Could not open video. Try re-encoding to MP4 (H.264).")
#             try:
#                 os.unlink(tmp_path)
#             except OSError:
#                 pass
#         else:
#             total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#             fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
#             vid_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#             vid_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#             duration_s   = total_frames / fps
#
#             st.markdown(f"""
# <div class="card">
#   <div class="card-label">Video Info</div>
#   <span style="font-family:monospace;font-size:.82rem;color:#6a7a9a">
#     {vid_file.name} &nbsp;&middot;&nbsp; {vid_w}&times;{vid_h}
#     &nbsp;&middot;&nbsp; {total_frames} frames
#     &nbsp;&middot;&nbsp; {fps:.1f} fps
#     &nbsp;&middot;&nbsp; {duration_s:.1f} s
#   </span>
# </div>
# """, unsafe_allow_html=True)
#
#             cap.release()   # release before user clicks — reopen on demand
#
#             process_btn = st.button("Process Video", key="vid_process")
#
#             if process_btn:
#                 cap = cv2.VideoCapture(tmp_path)
#                 frames_to_process = min(max_frames, total_frames)
#                 sampled_indices   = list(range(0, frames_to_process, frame_skip))
#
#                 progress    = st.progress(0, text="Starting...")
#                 annotated_frames = []
#                 bump_count       = 0
#                 total_inf_ms     = 0.0
#
#                 for i, target_f in enumerate(sampled_indices):
#                     cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
#                     ret, frame = cap.read()
#                     if not ret:
#                         break
#
#                     out      = run_inference(model, frame, conf_threshold, iou_threshold)
#                     ann      = out["annotated_image"]
#                     inf_ms   = out["inference_time_ms"]
#                     has_bump = out["has_speed_bump"]
#                     summary  = get_detection_summary(out["detections"])
#
#                     total_inf_ms += inf_ms
#                     if has_bump:
#                         bump_count += 1
#
#                     ann = create_result_banner(
#                         ann, has_bump, summary["top_confidence"], inf_ms
#                     )
#                     annotated_frames.append(
#                         bgr_to_rgb(resize_for_display(ann, max_dim=400))
#                     )
#
#                     pct = int((i + 1) / len(sampled_indices) * 100)
#                     progress.progress(
#                         pct / 100,
#                         text=f"Frame {target_f}/{frames_to_process} — "
#                              f"bumps found: {bump_count}"
#                     )
#
#                 cap.release()
#                 try:
#                     os.unlink(tmp_path)
#                 except OSError:
#                     pass
#
#                 progress.empty()
#
#                 # Summary metrics
#                 processed = len(annotated_frames)
#                 bump_pct  = bump_count / max(1, processed) * 100
#                 avg_ms    = total_inf_ms / max(1, processed)
#
#                 st.markdown("---")
#                 c1, c2, c3, c4 = st.columns(4)
#                 c1.metric("Frames processed", processed)
#                 c2.metric("Bump detections",  bump_count)
#                 c3.metric("Bump frequency",   f"{bump_pct:.1f}%")
#                 c4.metric("Avg inference",    f"{avg_ms:.0f} ms")
#
#                 if bump_pct > 30:
#                     st.error(
#                         f"ADAS Advisory: Speed bump detected in {bump_pct:.0f}% "
#                         "of sampled frames. Recommend caution on this road segment."
#                     )
#                 else:
#                     st.info(
#                         f"ADAS Advisory: Speed bump in {bump_pct:.0f}% of frames. "
#                         "Road largely clear."
#                     )
#
#                 # Frame grid (3 columns)
#                 st.markdown("#### Processed Frames")
#                 COLS = 3
#                 for row_start in range(0, len(annotated_frames), COLS):
#                     cols = st.columns(COLS)
#                     batch = annotated_frames[row_start: row_start + COLS]
#                     for ci, frame_rgb in enumerate(batch):
#                         frame_no = sampled_indices[row_start + ci]
#                         cols[ci].image(
#                             frame_rgb,
#                             caption=f"Frame {frame_no}",
#                             use_container_width=True,
#                         )
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # WEBCAM TAB
# # ══════════════════════════════════════════════════════════════════════════════
# with tab_webcam:
#     st.markdown("#### Live Webcam Detection")
#     st.caption(
#         "Captures a snapshot from your webcam and runs speed bump detection. "
#         "Simulates dashcam-style ADAS inference."
#     )
#
#     if not model_ready:
#         st.warning(MODEL_MISSING_MSG)
#     else:
#         cam_image = st.camera_input(
#             "Point camera at a road and click the shutter button",
#             key="webcam_capture",
#             label_visibility="collapsed",
#         )
#
#         if cam_image is None:
#             empty_state(
#                 "📸",
#                 "Click the camera button above to capture a frame",
#                 "Point at a road surface or dashcam footage",
#             )
#         else:
#             cam_bytes = cam_image.read()
#
#             # Guard: decode
#             try:
#                 cam_bgr = image_from_bytes(cam_bytes)
#             except ValueError as e:
#                 st.error(f"Could not decode webcam image: {e}")
#                 st.stop()
#
#             h, w = cam_bgr.shape[:2]
#
#             with st.spinner("Analysing webcam frame..."):
#                 try:
#                     out = run_inference(model, cam_bgr, conf_threshold, iou_threshold)
#                 except Exception as e:
#                     st.error(f"Inference error: {e}")
#                     st.stop()
#
#             ann      = out["annotated_image"]
#             inf_ms   = out["inference_time_ms"]
#             has_bump = out["has_speed_bump"]
#             summary  = get_detection_summary(out["detections"])
#
#             if show_banner:
#                 ann = create_result_banner(
#                     ann, has_bump, summary["top_confidence"], inf_ms
#                 )
#
#             col_cam, col_info = st.columns([1.6, 1])
#
#             with col_cam:
#                 st.markdown('<div class="card-label">Detection Result</div>',
#                             unsafe_allow_html=True)
#                 st.image(bgr_to_rgb(resize_for_display(ann, 800)),
#                          use_container_width=True)
#
#             with col_info:
#                 st.markdown("#### Frame Analysis")
#                 render_stats(summary, inf_ms)
#
#             st.divider()
#             adas_advisory(has_bump)
#             st.caption(
#                 f"Frame: {w}x{h} px  |  "
#                 f"Inference: {inf_ms:.1f} ms on CPU  |  "
#                 "Click shutter again to re-capture"
#             )
