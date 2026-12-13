"""Unit tests for detailed detection error analysis."""

import sys
import unittest
from pathlib import Path

import torch
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))

from analyze_detection_errors import (
    match_detections,
    classify_false_positive,
    classify_false_negative,
    get_object_size,
)
from evaluate import count_false_positives


class TestDetectionErrors(unittest.TestCase):

    def setUp(self):
        self.gt_boxes = torch.tensor(
            [[0.0, 0.0, 100.0, 100.0]]
        )
        self.gt_classes = torch.tensor([0])

    def check_case(
        self,
        boxes,
        classes,
        confidences,
        expected_tp,
        expected_fp,
        expected_fn,
        fp_types,
        fn_types,
        empty_gt=False,
    ):
        pred_boxes = torch.tensor(
            boxes, dtype=torch.float32
        ).reshape(-1, 4)

        pred_classes = torch.tensor(
            classes, dtype=torch.long
        )

        pred_conf = torch.tensor(
            confidences, dtype=torch.float32
        )

        if empty_gt:
            gt_boxes = torch.empty((0, 4))
            gt_classes = torch.empty(
                (0,), dtype=torch.long
            )
        else:
            gt_boxes = self.gt_boxes
            gt_classes = self.gt_classes

        matches = match_detections(
            pred_boxes,
            pred_classes,
            pred_conf,
            gt_boxes,
            gt_classes,
        )

        matched_gt = {
            match["gt_idx"]
            for match in matches.values()
        }

        tp = len(matches)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp

        self.assertEqual(tp, expected_tp)
        self.assertEqual(fp, expected_fp)
        self.assertEqual(fn, expected_fn)

        official_fp = count_false_positives(
            pred_boxes,
            pred_classes,
            pred_conf,
            gt_boxes,
            gt_classes,
        )

        self.assertEqual(fp, official_fp)

        ious = box_iou(pred_boxes, gt_boxes)

        actual_fp_types = [
            classify_false_positive(
                idx,
                pred_classes,
                gt_classes,
                ious,
                matches,
            )
            for idx in range(len(pred_boxes))
            if idx not in matches
        ]

        actual_fn_types = [
            classify_false_negative(
                idx,
                pred_classes,
                gt_classes,
                ious,
            )
            for idx in range(len(gt_boxes))
            if idx not in matched_gt
        ]

        self.assertEqual(actual_fp_types, fp_types)
        self.assertEqual(actual_fn_types, fn_types)

    def test_correct_detection(self):
        self.check_case(
            [[0, 0, 100, 100]],
            [0], [0.9],
            1, 0, 0,
            [], [],
        )

    def test_classification_error(self):
        self.check_case(
            [[0, 0, 100, 100]],
            [1], [0.9],
            0, 1, 1,
            ["classification"],
            ["classification"],
        )

    def test_localization_error(self):
        self.check_case(
            [[0, 0, 50, 50]],
            [0], [0.9],
            0, 1, 1,
            ["localization"],
            ["localization"],
        )

    def test_duplicate_detection(self):
        self.check_case(
            [
                [0, 0, 100, 100],
                [0, 0, 100, 100],
            ],
            [0, 0], [0.9, 0.8],
            1, 1, 0,
            ["duplicate"], [],
        )

    def test_background_error(self):
        self.check_case(
            [[200, 200, 300, 300]],
            [0], [0.9],
            0, 1, 1,
            ["background"],
            ["missed"],
        )

    def test_negative_image(self):
        self.check_case(
            [[0, 0, 100, 100]],
            [0], [0.9],
            0, 1, 0,
            ["background"], [],
            empty_gt=True,
        )

    def test_missed_object(self):
        self.check_case(
            [], [], [],
            0, 0, 1,
            [], ["missed"],
        )

    def test_correct_negative_image(self):
        self.check_case(
            [], [], [],
            0, 0, 0,
            [], [],
            empty_gt=True,
        )

    def test_classification_localization_error(self):
        self.check_case(
            [[0, 0, 50, 50]],
            [1], [0.9],
            0, 1, 1,
            ["classification_localization"],
            ["classification_localization"],
        )

    def test_object_size(self):
        cases = [
            ([0, 0, 5, 5], 0.0025, "small"),
            ([0, 0, 10, 10], 0.01, "medium"),
            ([0, 0, 20, 20], 0.04, "medium"),
            ([0, 0, 20, 50], 0.10, "large"),
            ([0, 0, 50, 50], 0.25, "large"),
        ]

        for box, expected_area, expected_size in cases:
            with self.subTest(box=box):
                area, size = get_object_size(
                    box, 100, 100
                )

                self.assertAlmostEqual(
                    area, expected_area
                )
                self.assertEqual(size, expected_size)


if __name__ == "__main__":
    unittest.main()