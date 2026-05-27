"""
video_processor.py — Standalone video file processing script
Run from the project root:
    python src/video_processor.py --input road.mp4 --output output.mp4

Options:
  --model      Path to best.pt          (default: models/best.pt)
  --conf       Confidence threshold      (default: 0.40)
  --iou        NMS IoU threshold         (default: 0.45)
  --skip       Process every N frames    (default: 1 = every frame)
  --output     video path         (default: output_detected.mp4)
  --show       Display frames in a window while processing
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Make sure src/ is importable when called from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2

from src.inference import load_model, run_inference
from src.utils import create_result_banner, get_detection_summary


def process_video(
    input_path:  str,
    output_path: str,
    model_path:  str  = "models/best.pt",
    conf:        float = 0.40,
    iou:         float = 0.45,
    skip:        int   = 1,
    show:        bool  = False,
) -> dict:
    """
    Process a video file frame-by-frame, annotate detections, write output.
    """
    # ── Load model ────────────────────────────────────────────────────────────
    print(f"Loading model from: {model_path}")
    model = load_model(model_path)
    print("Model loaded on CPU.")

    # ── Open input ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {input_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    orig_width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Input  : {input_path}")
    print(f"Size   : {orig_width}x{orig_height}  |  {total_frames} frames  |  {fps:.2f} fps")

    # We initialize the VideoWriter later, because the banner increases the frame height
    out = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # ── Process ───────────────────────────────────────────────────────────────
    stats = {
        "total_frames":     total_frames,
        "processed_frames": 0,
        "bump_frames":      0,
        "total_inf_ms":     0.0,
    }

    frame_idx = 0

    # State tracking for skipped frames to keep video playback smooth
    last_detections = []
    last_has_bump   = False
    last_top_conf   = 0.0
    last_inf_ms     = 0.0

    print(f"\nProcessing (every {skip} frame(s))...")
    t0 = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % skip == 0:
            # 1. Run inference on this frame
            result   = run_inference(model, frame, conf, iou)
            ann      = result["annotated_image"]
            inf_ms   = result["inference_time_ms"]
            has_bump = result["has_speed_bump"]
            summary  = get_detection_summary(result["detections"])

            # 2. Save state for subsequent skipped frames
            last_detections = result["detections"]
            last_has_bump   = has_bump
            last_top_conf   = summary["top_confidence"]
            last_inf_ms     = inf_ms

            stats["processed_frames"] += 1
            stats["total_inf_ms"]     += inf_ms
            if has_bump:
                stats["bump_frames"] += 1
        else:
            # 3. Handle skipped frames: Draw last known boxes on the CURRENT frame
            # This prevents the video from freezing/stuttering while skipping
            ann = frame.copy()
            box_thickness = max(2, int(orig_height / 400.0))

            for det in last_detections:
                box = det["bbox"]
                x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                # Use standard colors without redrawing the full background labels
                color = (0, 220, 100) if "speed" in det["class_name"].lower() else (220, 60, 60)
                cv2.rectangle(ann, (x1, y1), (x2, y2), color, box_thickness)

        # Apply the result banner to both processed and skipped frames
        ann = create_result_banner(
            ann, last_has_bump, last_top_conf, last_inf_ms
        )

        # ── Lazy Initialize VideoWriter ───────────────────────────────────────
        # Now that we know the final shape of the image (with banner), create the writer
        if out is None:
            final_h, final_w = ann.shape[:2]
            out = cv2.VideoWriter(output_path, fourcc, fps, (final_w, final_h))
            if not out.isOpened():
                cap.release()
                raise IOError(f"Cannot write video to: {output_path}")

        out.write(ann)

        if show:
            # Resize display window if the video is massive (e.g., 4k)
            disp = ann
            if disp.shape[1] > 1000:
                scale = 1000 / disp.shape[1]
                disp = cv2.resize(disp, (1000, int(disp.shape[0] * scale)))
            cv2.imshow("Speed Bump Detection", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nStopped by user.")
                break

        frame_idx += 1

        # Progress every 50 processed frames
        if stats["processed_frames"] % 50 == 0 and stats["processed_frames"] > 0 and (frame_idx % skip == 0):
            elapsed  = time.perf_counter() - t0
            pct      = frame_idx / max(1, total_frames) * 100
            avg_ms   = stats["total_inf_ms"] / stats["processed_frames"]
            print(f"  {pct:5.1f}%  frame {frame_idx}/{total_frames}"
                  f"  |  avg inference: {avg_ms:.1f} ms"
                  f"  |  bumps: {stats['bump_frames']}")

    # ── Clean up ──────────────────────────────────────────────────────────────
    cap.release()
    if out is not None:
        out.release()
    if show:
        cv2.destroyAllWindows()

    elapsed   = time.perf_counter() - t0
    proc      = stats["processed_frames"]
    bump_pct  = stats["bump_frames"] / max(1, proc) * 100
    avg_inf   = stats["total_inf_ms"] / max(1, proc)

    print(f"\n{'='*55}")
    print(f"  OUTPUT : {output_path}")
    print(f"  Frames processed : {proc}")
    print(f"  Bump detections  : {stats['bump_frames']} ({bump_pct:.1f}%)")
    print(f"  Avg inference    : {avg_inf:.1f} ms / frame")
    print(f"  Total time       : {elapsed:.1f} s")
    print(f"{'='*55}")

    stats["bump_pct"]      = bump_pct
    stats["avg_inf_ms"]    = avg_inf
    stats["elapsed_s"]     = elapsed
    stats["output_path"]   = output_path
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Speed Bump Detection — Video Processor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",  required=True, help="Input video path")
    parser.add_argument("--output", default="output_detected.mp4",
                        help="Output video path")
    parser.add_argument("--model",  default="models/best.pt",
                        help="Path to YOLOv8 best.pt")
    parser.add_argument("--conf",   type=float, default=0.40,
                        help="Confidence threshold (0-1)")
    parser.add_argument("--iou",    type=float, default=0.45,
                        help="NMS IoU threshold (0-1)")
    parser.add_argument("--skip",   type=int,   default=1,
                        help="Process every N frames")
    parser.add_argument("--show",   action="store_true",
                        help="Display output window while processing")
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"ERROR: Input video not found: {args.input}")
        sys.exit(1)

    if not Path(args.model).exists():
        print(f"ERROR: Model not found: {args.model}")
        print("Run train_colab.ipynb in Google Colab and download best.pt")
        sys.exit(1)

    process_video(
        input_path  = args.input,
        output_path = args.output,
        model_path  = args.model,
        conf        = args.conf,
        iou         = args.iou,
        skip        = args.skip,
        show        = args.show,
    )


if __name__ == "__main__":
    main()