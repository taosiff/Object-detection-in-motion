"""Core motion-filtered object detection and centroid tracking utilities."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import math

import cv2
import numpy as np

COCO_CLASS_NAMES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
    "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)


@dataclass
class MotionDetectorConfig:
    """Configuration parameters for motion-filtered object detection and tracking."""

    motion_threshold: int = 25
    min_motion_area: float = 400.0
    roi_motion_ratio: float = 0.10
    match_distance: float = 50.0
    blur_kernel: Tuple[int, int] = (21, 21)
    dilate_iterations: int = 2
    conf: float = 0.35
    iou: float = 0.45
    max_det: int = 100


@dataclass
class Detection:
    """Single object detection in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls_id: int
    cls_name: str

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class FrameResult:
    """Output from processing a single video frame."""

    annotated_frame: np.ndarray
    motion_display: np.ndarray
    motion_mask: np.ndarray
    motion_detected: bool
    raw_detections: int
    tracked_count: int
    tracked_objects: Dict[str, dict] = field(default_factory=dict)


def preprocess_gray(frame: np.ndarray, blur_kernel: Tuple[int, int] = (21, 21)) -> np.ndarray:
    """Convert a BGR frame to a Gaussian-blurred grayscale image."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, blur_kernel, 0)


def compute_motion_mask(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    motion_threshold: int = 25,
    min_motion_area: float = 400.0,
    dilate_iterations: int = 2,
) -> Tuple[np.ndarray, bool]:
    """Compute a binary motion mask from two consecutive grayscale frames."""
    frame_diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(frame_diff, motion_threshold, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=dilate_iterations)
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_mask = np.zeros_like(thresh)
    motion_detected = False
    for contour in contours:
        if cv2.contourArea(contour) > min_motion_area:
            motion_detected = True
            cv2.drawContours(motion_mask, [contour], 0, 255, -1)

    return motion_mask, motion_detected


def is_object_in_motion(
    motion_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    roi_motion_ratio: float = 0.10,
) -> bool:
    """Return True if the fraction of active motion pixels inside bbox exceeds roi_motion_ratio."""
    height, width = motion_mask.shape[:2]
    x1, y1, x2, y2 = bbox
    x1_c = max(0, min(width, x1))
    y1_c = max(0, min(height, y1))
    x2_c = max(0, min(width, x2))
    y2_c = max(0, min(height, y2))

    if x2_c <= x1_c or y2_c <= y1_c:
        return False

    object_roi = motion_mask[y1_c:y2_c, x1_c:x2_c]
    if object_roi.size == 0:
        return False

    return bool(np.count_nonzero(object_roi) > (object_roi.size * roi_motion_ratio))


def annotate_frame(
    frame: np.ndarray,
    tracked_objects: Dict[str, dict],
    motion_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw tracked bounding boxes on a copy of frame and build the motion overlay."""
    annotated = frame.copy()
    for obj_info in tracked_objects.values():
        x1, y1, x2, y2 = obj_info["bbox"]
        conf = obj_info["conf"]
        cls_name = obj_info["class"]
        color = (0, int(255 * conf), int(255 * (1 - conf)))
        label = f"{cls_name} {conf:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        label_top = max(0, y1 - label_size[1] - 10)
        cv2.rectangle(annotated, (x1, label_top), (x1 + label_size[0], y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1, max(label_size[1], y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    motion_bgr = cv2.cvtColor(motion_mask, cv2.COLOR_GRAY2BGR)
    motion_display = cv2.addWeighted(annotated, 0.8, motion_bgr, 0.2, 0)
    return annotated, motion_display


class MotionObjectTracker:
    """Tracks detected objects that exhibit frame-to-frame motion."""

    def __init__(self, config: Optional[MotionDetectorConfig] = None) -> None:
        self.config = config or MotionDetectorConfig()
        self.prev_frame: Optional[np.ndarray] = None
        self.tracked_objects: Dict[str, dict] = {}

    def reset(self) -> None:
        """Clear all currently tracked objects."""
        self.tracked_objects.clear()

    def update(self, frame: np.ndarray, detections: Sequence[Detection]) -> FrameResult:
        """Process one frame and its detections, updating tracked moving objects."""
        gray = preprocess_gray(frame, self.config.blur_kernel)

        if self.prev_frame is None:
            self.prev_frame = gray
            empty_mask = np.zeros(gray.shape, dtype=np.uint8)
            annotated, motion_display = annotate_frame(frame, self.tracked_objects, empty_mask)
            return FrameResult(
                annotated_frame=annotated,
                motion_display=motion_display,
                motion_mask=empty_mask,
                motion_detected=False,
                raw_detections=len(detections),
                tracked_count=0,
                tracked_objects={},
            )

        motion_mask, motion_detected = compute_motion_mask(
            self.prev_frame,
            gray,
            motion_threshold=self.config.motion_threshold,
            min_motion_area=self.config.min_motion_area,
            dilate_iterations=self.config.dilate_iterations,
        )

        current_frame_objects: Dict[str, dict] = {}
        in_motion_ids = set()
        for det in detections:
            cx, cy = det.center
            obj_id = f"{det.cls_name}_{cx}_{cy}"
            obj_record = {
                "class": det.cls_name,
                "conf": det.conf,
                "bbox": det.bbox,
                "center": (cx, cy),
            }
            current_frame_objects[obj_id] = obj_record
            if motion_detected and is_object_in_motion(
                motion_mask, det.bbox, self.config.roi_motion_ratio
            ):
                in_motion_ids.add(obj_id)

        matched_curr_ids = self._associate_tracks(current_frame_objects)
        for obj_id in in_motion_ids:
            if obj_id not in matched_curr_ids:
                self.tracked_objects[obj_id] = current_frame_objects[obj_id]

        self.prev_frame = gray

        annotated, motion_display = annotate_frame(frame, self.tracked_objects, motion_mask)
        return FrameResult(
            annotated_frame=annotated,
            motion_display=motion_display,
            motion_mask=motion_mask,
            motion_detected=motion_detected,
            raw_detections=len(detections),
            tracked_count=len(self.tracked_objects),
            tracked_objects=dict(self.tracked_objects),
        )

    def _associate_tracks(self, current_frame_objects: Dict[str, dict]) -> set:
        """Match existing tracked objects to current detections by nearest centroid."""
        obj_ids_to_remove: List[str] = []
        matched_curr_ids = set()
        for obj_id, tracked in self.tracked_objects.items():
            cls_name = tracked["class"]
            old_center = tracked["center"]
            best_match: Optional[str] = None
            min_distance = float("inf")

            for curr_id, curr_obj in current_frame_objects.items():
                if curr_id in matched_curr_ids:
                    continue
                if curr_obj["class"] == cls_name:
                    curr_center = curr_obj["center"]
                    distance = math.hypot(
                        curr_center[0] - old_center[0],
                        curr_center[1] - old_center[1],
                    )
                    if distance < self.config.match_distance and distance < min_distance:
                        min_distance = distance
                        best_match = curr_id

            if best_match is not None:
                self.tracked_objects[obj_id] = current_frame_objects[best_match]
                matched_curr_ids.add(best_match)
            else:
                obj_ids_to_remove.append(obj_id)

        for obj_id in obj_ids_to_remove:
            del self.tracked_objects[obj_id]
        return matched_curr_ids
