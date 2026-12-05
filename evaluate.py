"""Evaluate YOLOv8x motion-filtered object detection on a video and export demo assets."""

import argparse
from collections import defaultdict
import json
import os
import statistics
import time
from typing import Dict, List

import cv2
from PIL import Image
import torch
from ultralytics import YOLO
import ultralytics

from detect import configure_device, extract_detections
from motion_detector import MotionDetectorConfig, MotionObjectTracker


def percentile(values: List[float], pct: float) -> float:
    """Compute linear-interpolated percentile of a non-empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def evaluate_video(
    source_path: str,
    output_video_path: str,
    output_gif_path: str,
    results_json_path: str,
    results_md_path: str,
    model_path: str = "yolov8x.pt",
) -> dict:
    """Run benchmark and export annotated demo video, GIF preview, and metrics."""
    os.makedirs(os.path.dirname(output_video_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(results_json_path) or ".", exist_ok=True)

    device = configure_device("auto")
    use_half = False
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    model = YOLO(model_path)
    model.to(device)

    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {source_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    config = MotionDetectorConfig()
    tracker = MotionObjectTracker(config=config)

    infer_times_ms: List[float] = []
    pipeline_times_ms: List[float] = []
    gif_frames: List[Image.Image] = []

    raw_by_class: Dict[str, int] = defaultdict(int)
    tracked_by_class: Dict[str, int] = defaultdict(int)
    tracked_confs_by_class: Dict[str, List[float]] = defaultdict(list)

    frames_processed = 0
    motion_frames = 0
    total_raw = 0
    total_tracked = 0

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            t_start = time.perf_counter()
            results = list(
                model(
                    frame,
                    stream=False,
                    conf=config.conf,
                    iou=config.iou,
                    agnostic_nms=True,
                    max_det=config.max_det,
                    device=device,
                    half=use_half,
                    verbose=False,
                )
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_infer = time.perf_counter()

            detections = extract_detections(results)
            frame_res = tracker.update(frame, detections)
            t_end = time.perf_counter()

            infer_times_ms.append((t_infer - t_start) * 1000.0)
            pipeline_times_ms.append((t_end - t_start) * 1000.0)

            frames_processed += 1
            if frame_res.motion_detected:
                motion_frames += 1

            total_raw += len(detections)
            for det in detections:
                raw_by_class[det.cls_name] += 1

            total_tracked += frame_res.tracked_count
            for obj in frame_res.tracked_objects.values():
                cls_name = obj["class"]
                tracked_by_class[cls_name] += 1
                tracked_confs_by_class[cls_name].append(obj["conf"])

            writer.write(frame_res.annotated_frame)

            # Sample every 2nd frame for compact README GIF (~15 fps)
            if frames_processed % 2 == 1:
                rgb = cv2.cvtColor(frame_res.annotated_frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                pil_img.thumbnail((360, 640), Image.Resampling.LANCZOS)
                gif_frames.append(pil_img)
    finally:
        cap.release()
        writer.release()

    if gif_frames:
        gif_frames[0].save(
            output_gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=67,
            loop=0,
            optimize=True,
        )

    # Steady-state timings exclude frame 0 CUDA warmup
    steady_infer = infer_times_ms[1:] if len(infer_times_ms) > 1 else infer_times_ms
    steady_pipe = pipeline_times_ms[1:] if len(pipeline_times_ms) > 1 else pipeline_times_ms
    mean_pipe_ms = statistics.mean(steady_pipe) if steady_pipe else 0.0
    effective_fps = 1000.0 / mean_pipe_ms if mean_pipe_ms > 0 else 0.0
    suppression_rate = (1.0 - (total_tracked / total_raw)) * 100.0 if total_raw > 0 else 0.0

    per_class = {}
    for cls_name in sorted(set(raw_by_class.keys()) | set(tracked_by_class.keys())):
        confs = tracked_confs_by_class.get(cls_name, [])
        per_class[cls_name] = {
            "raw_detections": raw_by_class.get(cls_name, 0),
            "tracked_detections": tracked_by_class.get(cls_name, 0),
            "mean_tracked_conf": round(statistics.mean(confs), 4) if confs else None,
        }

    summary = {
        "environment": {
            "device": str(device),
            "precision": "FP16" if use_half else "FP32",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "opencv_version": cv2.__version__,
        },
        "video": {
            "source": source_path,
            "resolution": f"{width}x{height}",
            "source_fps": round(fps, 2),
            "frames_processed": frames_processed,
            "motion_active_frames": motion_frames,
        },
        "performance_steady_state": {
            "mean_inference_ms": round(statistics.mean(steady_infer), 2),
            "median_inference_ms": round(statistics.median(steady_infer), 2),
            "p95_inference_ms": round(percentile(steady_infer, 95), 2),
            "mean_pipeline_ms": round(mean_pipe_ms, 2),
            "median_pipeline_ms": round(statistics.median(steady_pipe), 2),
            "p95_pipeline_ms": round(percentile(steady_pipe, 95), 2),
            "effective_fps": round(effective_fps, 2),
        },
        "detection_filtering": {
            "total_raw_detections": total_raw,
            "total_tracked_detections": total_tracked,
            "static_suppression_pct": round(suppression_rate, 2),
        },
        "per_class": per_class,
        "artifacts": {
            "demo_video": output_video_path,
            "demo_gif": output_gif_path,
        },
    }

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_lines = [
        "# Evaluation Results",
        "",
        f"- **Source Video**: `{source_path}` ({width}x{height}, {frames_processed} frames @ {fps:.2f} FPS)",
        f"- **Hardware / Runtime**: {gpu_name} (`{device}`), PyTorch `{torch.__version__}`, Ultralytics `{ultralytics.__version__}`",
        "",
        "## Latency & Throughput (Steady-State, excluding frame 0 warmup)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Mean Inference Latency | {summary['performance_steady_state']['mean_inference_ms']} ms |",
        f"| Median / P95 Inference Latency | {summary['performance_steady_state']['median_inference_ms']} ms / {summary['performance_steady_state']['p95_inference_ms']} ms |",
        f"| Mean End-to-End Pipeline Latency | {summary['performance_steady_state']['mean_pipeline_ms']} ms |",
        f"| Effective Throughput | {summary['performance_steady_state']['effective_fps']} FPS |",
        "",
        "## Motion-Filtered Detection Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Frames with Motion Detected | {motion_frames} / {frames_processed} |",
        f"| Total Raw YOLOv8x Detections | {total_raw} |",
        f"| Total Motion-Filtered Tracked Detections | {total_tracked} |",
        f"| Static / Non-Moving Suppression | {summary['detection_filtering']['static_suppression_pct']}% |",
        "",
        "## Per-Class Breakdown",
        "",
        "| Class | Raw Detections | Motion-Tracked Detections | Mean Tracked Confidence |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cls_name, stats in per_class.items():
        conf_str = f"{stats['mean_tracked_conf']:.3f}" if stats["mean_tracked_conf"] is not None else "—"
        md_lines.append(
            f"| `{cls_name}` | {stats['raw_detections']} | {stats['tracked_detections']} | {conf_str} |"
        )

    with open(results_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8x motion detection pipeline.")
    parser.add_argument("--source", default="objdetection.mp4")
    parser.add_argument("--output-video", default="assets/demo_output.mp4")
    parser.add_argument("--output-gif", default="assets/demo.gif")
    parser.add_argument("--results-json", default="results/evaluation_results.json")
    parser.add_argument("--results-md", default="results/evaluation_summary.md")
    parser.add_argument("--model", default="yolov8x.pt")
    args = parser.parse_args()

    summary = evaluate_video(
        source_path=args.source,
        output_video_path=args.output_video,
        output_gif_path=args.output_gif,
        results_json_path=args.results_json,
        results_md_path=args.results_md,
        model_path=args.model,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
