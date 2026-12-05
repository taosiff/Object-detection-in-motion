# Object Detection in Motion (YOLOv8x + Motion Filtering)

Real-time **motion-filtered object detection and centroid tracking** built with **YOLOv8x**, **OpenCV**, and **PyTorch (CUDA)**. Instead of cluttering the output with static background objects, the pipeline combines frame-differencing motion masks with YOLOv8x bounding boxes so only objects exhibiting active motion are admitted and tracked.

## Key Features

- **Motion-Gated Detection**: Filters out stationary background detections by requiring active pixel motion (>10% of bounding box ROI by default) before admitting a new track.
- **Nearest-Centroid Class-Aware Tracking**: Associates moving objects across consecutive frames using Euclidean centroid distance (`< 50 px`) and class consistency, automatically pruning disappeared tracks.
- **CUDA & TF32 Accelerated**: Uses PyTorch CUDA with TF32 enabled on supported NVIDIA GPUs, with CLI options for CPU fallback and headless execution.
- **Interactive & Headless Modes**: Supports live webcam (`--source 0`) with keyboard controls (`q` to quit, `r` to reset tracks) as well as headless video processing (`--source objdetection.mp4 --no-display`).

---

## Demo Video

![Motion-Filtered YOLOv8x Demo](assets/demo.gif)

- **Processed Demo Video**: [`assets/demo_output.mp4`](assets/demo_output.mp4)
- **Sample Input Video**: [`objdetection.mp4`](objdetection.mp4)

---

## Architecture Diagram

```mermaid
flowchart TD
    A["Video Source (Webcam / MP4)"] --> B["Read BGR Frame"]
    B --> C["Preprocess: Grayscale + Gaussian Blur (21x21)"]
    B --> D["YOLOv8x Inference (CUDA / TF32, conf=0.35, iou=0.45)"]

    C --> E{"Previous Frame Exists?"}
    E -- No --> F["Initialize prev_frame"]
    E -- Yes --> G["Frame Diff: absdiff(prev, curr)"]
    G --> H["Binary Threshold (25) + Dilate (2x)"]
    H --> I["Find Contours & Filter (area > 400 px)"]
    I --> J["Binary Motion Mask"]

    D --> K["Raw Detections (bbox, class, conf)"]
    J --> L["ROI Motion Gate (motion pixels > 10% of bbox)"]
    K --> L

    L --> M["Nearest-Centroid Tracker (same class, dist < 50 px)"]
    M --> N["Update Active Tracks / Prune Lost Tracks"]
    N --> O["Annotate Frame & Blend Motion Overlay"]
    O --> P["Save Video Output & Optional Display"]
```

---

## Project Structure

```text
Object-detection-in-motion/
├── assets/
│   ├── demo.gif                  # Animated preview of motion-filtered detections
│   └── demo_output.mp4           # Annotated output video generated from objdetection.mp4
├── results/
│   ├── evaluation_results.json   # Structured benchmark & per-class metrics
│   └── evaluation_summary.md     # Markdown evaluation report
├── tests/
│   └── test_motion_detector.py   # Unit & integration tests (unittest)
├── detect.py                     # CLI entrypoint for webcam or video inference
├── motion_detector.py            # Core motion mask, ROI gating, and centroid tracker
├── evaluate.py                   # Benchmark & demo artifact generator
├── objdetection.mp4              # Sample input video
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/taosiff/Object-detection-in-motion.git
   cd Object-detection-in-motion
   ```

2. **Create a virtual environment and install dependencies**:
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source venv/bin/activate

   pip install -r requirements.txt
   ```

> **Note**: `yolov8x.pt` is automatically downloaded by Ultralytics on first run if not already present in the project directory.

---

## Usage

### Live Webcam (Default)
```bash
python detect.py
```
- Press `r` to reset tracked objects.
- Press `q` to quit.

### Process a Video File (Headless)
```bash
python detect.py --source objdetection.mp4 --output assets/demo_output.mp4 --no-display
```

### Run Benchmark & Regenerate Demo Assets
```bash
python evaluate.py --source objdetection.mp4
```

---

## Tests

The test suite in [`tests/test_motion_detector.py`](tests/test_motion_detector.py) covers:
- **Motion mask computation**: static frames, large moving regions, and sub-threshold noise rejection.
- **ROI motion gating**: active overlap detection, static region rejection, and out-of-bounds/empty bounding-box safety.
- **Centroid tracker**: admission of moving objects, suppression of stationary objects, multi-frame track persistence, class-mismatch isolation, lost-track pruning, and `reset()`.
- **CLI argument parsing**: camera index vs. file path resolution and flag overrides.

Run all tests with:
```bash
python -m unittest discover -s tests -v
```

Latest test run: **11 tests passed** (`OK` in `0.012s`).

---

## Evaluation Results

Evaluated on [`objdetection.mp4`](objdetection.mp4) (`480x848`, `117` frames @ `30.01 FPS`) using **NVIDIA GeForce RTX 3050 Ti Laptop GPU** (`cuda`, FP32, PyTorch `2.2.0+cu121`, Ultralytics `8.3.85`). Full machine-readable output is stored in [`results/evaluation_results.json`](results/evaluation_results.json) and [`results/evaluation_summary.md`](results/evaluation_summary.md).

### Latency & Throughput (Steady-State, excluding frame 0 CUDA warmup)

| Metric | Value |
| --- | --- |
| Mean Inference Latency | 40.48 ms |
| Median / P95 Inference Latency | 40.39 ms / 42.39 ms |
| Mean End-to-End Pipeline Latency | 45.81 ms |
| Effective Throughput | 21.83 FPS |

### Motion-Filtered Detection Summary

| Metric | Value |
| --- | --- |
| Frames with Motion Detected | 76 / 117 |
| Total Raw YOLOv8x Detections | 231 |
| Total Motion-Filtered Tracked Detections | 70 |
| Static / Non-Moving Suppression | 69.7% |

### Per-Class Breakdown

| Class | Raw Detections | Motion-Tracked Detections | Mean Tracked Confidence |
| --- | ---: | ---: | ---: |
| `cell phone` | 10 | 1 | 0.419 |
| `laptop` | 16 | 5 | 0.795 |
| `person` | 99 | 30 | 0.689 |
| `tvmonitor` | 106 | 34 | 0.846 |
