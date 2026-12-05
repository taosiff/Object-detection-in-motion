"""CLI entrypoint for YOLOv8x motion-filtered object detection and tracking."""

import argparse
from typing import Dict, List, Optional, Sequence, Union

import cv2
import torch
from ultralytics import YOLO

from motion_detector import (
    COCO_CLASS_NAMES,
    Detection,
    MotionDetectorConfig,
    MotionObjectTracker,
)


def configure_device(requested: str = "auto") -> torch.device:
    """Select CUDA if available (unless overridden) and enable TF32/cuDNN optimizations."""
    if requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def parse_source(source: str) -> Union[int, str]:
    """Parse --source as an integer camera index if numeric, otherwise as a file/stream path."""
    return int(source) if source.isdigit() else source


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time motion-filtered object detection and tracking with YOLOv8x."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (e.g. 0) or path to video file (default: 0).",
    )
    parser.add_argument(
        "--output",
        default="output.avi",
        help="Path to save the annotated output video (default: output.avi).",
    )
    parser.add_argument(
        "--model",
        default="yolov8x.pt",
        help="Path or name of the YOLOv8 weights file (default: yolov8x.pt).",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU threshold.")
    parser.add_argument(
        "--motion-threshold",
        type=int,
        default=25,
        help="Pixel intensity delta threshold for frame differencing.",
    )
    parser.add_argument(
        "--min-motion-area",
        type=float,
        default=400.0,
        help="Minimum contour area in pixels to qualify as motion.",
    )
    parser.add_argument(
        "--roi-motion-ratio",
        type=float,
        default=0.10,
        help="Minimum fraction of motion pixels inside a bounding box to track it.",
    )
    parser.add_argument(
        "--match-distance",
        type=float,
        default=50.0,
        help="Maximum centroid distance in pixels for frame-to-frame track association.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Use FP16 half-precision inference on CUDA to reduce VRAM usage.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening OpenCV GUI windows.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process.",
    )
    return parser.parse_args(argv)


def extract_detections(results, class_names: Sequence[str] = COCO_CLASS_NAMES) -> List[Detection]:
    """Convert Ultralytics YOLO results into Detection objects."""
    detections: List[Detection] = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    conf=conf,
                    cls_id=cls_id,
                    cls_name=cls_name,
                )
            )
    return detections


def run_detection(args: argparse.Namespace) -> Dict[str, Union[int, float, str]]:
    """Run the motion-filtered YOLOv8x detection loop on the configured video source."""
    device = configure_device(getattr(args, "device", "auto"))
    use_half = bool(getattr(args, "half", False) and device.type == "cuda")
    print(f"Using device: {device} (half={use_half})")

    model = YOLO(args.model)
    model.to(device)

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.source}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0:
        fps = 30.0

    fourcc = (
        cv2.VideoWriter_fourcc(*"mp4v")
        if str(args.output).lower().endswith(".mp4")
        else cv2.VideoWriter_fourcc("M", "J", "P", "G")
    )
    out = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))

    config = MotionDetectorConfig(
        motion_threshold=args.motion_threshold,
        min_motion_area=args.min_motion_area,
        roi_motion_ratio=args.roi_motion_ratio,
        match_distance=args.match_distance,
        conf=args.conf,
        iou=args.iou,
    )
    tracker = MotionObjectTracker(config=config)

    frames_processed = 0
    total_raw_detections = 0
    total_tracked_detections = 0

    try:
        while cap.isOpened():
            if args.max_frames is not None and frames_processed >= args.max_frames:
                break
            success, img = cap.read()
            if not success:
                break

            results = model(
                img,
                stream=True,
                conf=config.conf,
                iou=config.iou,
                agnostic_nms=True,
                max_det=config.max_det,
                device=device,
                half=use_half,
                verbose=False,
            )
            detections = extract_detections(results)
            frame_result = tracker.update(img, detections)

            frames_processed += 1
            total_raw_detections += frame_result.raw_detections
            total_tracked_detections += frame_result.tracked_count

            out.write(frame_result.annotated_frame)

            if not args.no_display:
                cv2.imshow("YOLOv8x Moving Object Detection", frame_result.annotated_frame)
                cv2.imshow("Motion Detection", frame_result.motion_display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    tracker.reset()
                    print("Tracked objects reset")
    finally:
        cap.release()
        out.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    return {
        "device": str(device),
        "frames_processed": frames_processed,
        "total_raw_detections": total_raw_detections,
        "total_tracked_detections": total_tracked_detections,
        "output": args.output,
    }


def main() -> None:
    args = parse_args()
    summary = run_detection(args)
    print(f"Finished: {summary}")


if __name__ == "__main__":
    main()
