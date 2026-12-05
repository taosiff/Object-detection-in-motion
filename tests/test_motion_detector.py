"""Unit and integration tests for motion-filtered object detection and tracking."""

import unittest
import numpy as np

from detect import parse_args, parse_source
from motion_detector import (
    Detection,
    MotionDetectorConfig,
    MotionObjectTracker,
    compute_motion_mask,
    is_object_in_motion,
    preprocess_gray,
)


def make_blank_frame(width: int = 320, height: int = 240) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


class TestMotionMask(unittest.TestCase):
    def test_identical_frames_no_motion(self) -> None:
        frame = make_blank_frame()
        gray1 = preprocess_gray(frame)
        gray2 = preprocess_gray(frame)
        mask, detected = compute_motion_mask(gray1, gray2, motion_threshold=25, min_motion_area=400)
        self.assertFalse(detected)
        self.assertEqual(int(np.count_nonzero(mask)), 0)

    def test_large_moving_object_triggers_motion(self) -> None:
        frame1 = make_blank_frame()
        frame2 = make_blank_frame()
        frame2[60:140, 80:160] = 255  # 80x80 = 6400 px >> 400

        gray1 = preprocess_gray(frame1)
        gray2 = preprocess_gray(frame2)
        mask, detected = compute_motion_mask(gray1, gray2, motion_threshold=25, min_motion_area=400)
        self.assertTrue(detected)
        self.assertGreater(int(np.count_nonzero(mask[60:140, 80:160])), 0)

    def test_small_noise_below_min_area_is_ignored(self) -> None:
        frame1 = make_blank_frame()
        frame2 = make_blank_frame()
        frame2[10:15, 10:15] = 255  # 5x5 = 25 px

        gray1 = preprocess_gray(frame1)
        gray2 = preprocess_gray(frame2)
        _, detected = compute_motion_mask(gray1, gray2, motion_threshold=25, min_motion_area=400)
        self.assertFalse(detected)


class TestRoiMotionCheck(unittest.TestCase):
    def test_roi_overlapping_motion_returns_true(self) -> None:
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[50:100, 50:100] = 255
        self.assertTrue(is_object_in_motion(mask, (50, 50, 100, 100), roi_motion_ratio=0.10))

    def test_roi_without_motion_returns_false(self) -> None:
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[50:100, 50:100] = 255
        self.assertFalse(is_object_in_motion(mask, (200, 150, 260, 210), roi_motion_ratio=0.10))

    def test_out_of_bounds_or_empty_bbox_is_safe(self) -> None:
        mask = np.zeros((240, 320), dtype=np.uint8)
        self.assertFalse(is_object_in_motion(mask, (400, 400, 450, 450), roi_motion_ratio=0.10))
        self.assertFalse(is_object_in_motion(mask, (10, 10, 10, 20), roi_motion_ratio=0.10))


class TestMotionObjectTracker(unittest.TestCase):
    def test_stationary_object_is_not_tracked_while_moving_object_is_tracked(self) -> None:
        config = MotionDetectorConfig(
            motion_threshold=25,
            min_motion_area=400,
            roi_motion_ratio=0.10,
            match_distance=50.0,
        )
        tracker = MotionObjectTracker(config=config)

        # Frame 0: static chair on right, person on left
        f0 = make_blank_frame(320, 240)
        f0[120:180, 220:280] = 200  # static object
        f0[60:140, 40:100] = 255    # moving object initial pos
        res0 = tracker.update(
            f0,
            [
                Detection(40, 60, 100, 140, 0.90, 0, "person"),
                Detection(220, 120, 280, 180, 0.85, 56, "chair"),
            ],
        )
        self.assertEqual(res0.tracked_count, 0)

        # Frame 1: person moves 15px right, chair stays put
        f1 = make_blank_frame(320, 240)
        f1[120:180, 220:280] = 200  # static
        f1[60:140, 55:115] = 255    # moved +15px
        res1 = tracker.update(
            f1,
            [
                Detection(55, 60, 115, 140, 0.92, 0, "person"),
                Detection(220, 120, 280, 180, 0.85, 56, "chair"),
            ],
        )
        self.assertTrue(res1.motion_detected)
        self.assertEqual(res1.tracked_count, 1)
        tracked_classes = [v["class"] for v in res1.tracked_objects.values()]
        self.assertEqual(tracked_classes, ["person"])

        # Frame 2: person moves another 15px right -> track persists
        f2 = make_blank_frame(320, 240)
        f2[120:180, 220:280] = 200
        f2[60:140, 70:130] = 255
        res2 = tracker.update(
            f2,
            [
                Detection(70, 60, 130, 140, 0.94, 0, "person"),
                Detection(220, 120, 280, 180, 0.85, 56, "chair"),
            ],
        )
        self.assertEqual(res2.tracked_count, 1)

        # Frame 3: person disappears -> track removed
        f3 = make_blank_frame(320, 240)
        f3[120:180, 220:280] = 200
        res3 = tracker.update(
            f3,
            [Detection(220, 120, 280, 180, 0.85, 56, "chair")],
        )
        self.assertEqual(res3.tracked_count, 0)

    def test_class_mismatch_does_not_associate(self) -> None:
        tracker = MotionObjectTracker()
        f0 = make_blank_frame()
        f1 = make_blank_frame()
        f1[50:120, 50:120] = 255

        tracker.update(f0, [Detection(50, 50, 120, 120, 0.9, 0, "person")])
        res1 = tracker.update(f1, [Detection(50, 50, 120, 120, 0.9, 0, "person")])
        self.assertEqual(res1.tracked_count, 1)

        # Same position, different class -> old track dropped
        f2 = f1.copy()
        res2 = tracker.update(f2, [Detection(50, 50, 120, 120, 0.9, 2, "car")])
        self.assertEqual(res2.tracked_count, 0)

    def test_reset_clears_tracks(self) -> None:
        tracker = MotionObjectTracker()
        f0 = make_blank_frame()
        f1 = make_blank_frame()
        f1[50:120, 50:120] = 255
        tracker.update(f0, [])
        res = tracker.update(f1, [Detection(50, 50, 120, 120, 0.9, 0, "person")])
        self.assertEqual(res.tracked_count, 1)
        tracker.reset()
        self.assertEqual(len(tracker.tracked_objects), 0)


class TestCliParsing(unittest.TestCase):
    def test_parse_source(self) -> None:
        self.assertEqual(parse_source("0"), 0)
        self.assertEqual(parse_source("objdetection.mp4"), "objdetection.mp4")

    def test_parse_args_defaults_and_overrides(self) -> None:
        args = parse_args(["--source", "objdetection.mp4", "--no-display", "--conf", "0.4"])
        self.assertEqual(args.source, "objdetection.mp4")
        self.assertTrue(args.no_display)
        self.assertAlmostEqual(args.conf, 0.4)


if __name__ == "__main__":
    unittest.main()
