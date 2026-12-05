# Evaluation Results

- **Source Video**: `objdetection.mp4` (480x848, 117 frames @ 30.01 FPS)
- **Hardware / Runtime**: NVIDIA GeForce RTX 3050 Ti Laptop GPU (`cuda`), PyTorch `2.2.0+cu121`, Ultralytics `8.3.85`

## Latency & Throughput (Steady-State, excluding frame 0 warmup)

| Metric | Value |
| --- | --- |
| Mean Inference Latency | 40.48 ms |
| Median / P95 Inference Latency | 40.39 ms / 42.39 ms |
| Mean End-to-End Pipeline Latency | 45.81 ms |
| Effective Throughput | 21.83 FPS |

## Motion-Filtered Detection Summary

| Metric | Value |
| --- | --- |
| Frames with Motion Detected | 76 / 117 |
| Total Raw YOLOv8x Detections | 231 |
| Total Motion-Filtered Tracked Detections | 70 |
| Static / Non-Moving Suppression | 69.7% |

## Per-Class Breakdown

| Class | Raw Detections | Motion-Tracked Detections | Mean Tracked Confidence |
| --- | ---: | ---: | ---: |
| `cell phone` | 10 | 1 | 0.419 |
| `laptop` | 16 | 5 | 0.795 |
| `person` | 99 | 30 | 0.689 |
| `tvmonitor` | 106 | 34 | 0.846 |
