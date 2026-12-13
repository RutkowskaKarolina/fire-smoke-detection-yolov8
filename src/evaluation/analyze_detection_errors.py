"""Detailed detection error analysis for the E0 baseline."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

from evaluate import load_yolo_labels, count_false_positives


def match_detections(
    pred_boxes,
    pred_classes,
    pred_conf,
    gt_boxes,
    gt_classes,
    match_iou=0.50,
):
    """Perform class-aware, one-to-one matching."""

    matches = {}
    matched_gt = set()

    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return matches

    ious = box_iou(pred_boxes, gt_boxes)
    order = torch.argsort(pred_conf, descending=True)

    for pred_idx in order.tolist():
        best_iou = match_iou
        best_gt = None

        for gt_idx in range(len(gt_boxes)):
            if gt_idx in matched_gt:
                continue

            if int(pred_classes[pred_idx]) != int(gt_classes[gt_idx]):
                continue

            iou = float(ious[pred_idx, gt_idx])

            if iou >= best_iou:
                best_iou = iou
                best_gt = gt_idx

        if best_gt is not None:
            matched_gt.add(best_gt)

            matches[pred_idx] = {
                "gt_idx": best_gt,
                "iou": best_iou,
            }

    return matches


def get_object_size(box, image_width, image_height):
    """Calculate relative bounding-box area and size category."""

    x1, y1, x2, y2 = map(float, box)

    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    relative_area = area / (image_width * image_height)

    if relative_area < 0.01:
        category = "small"
    elif relative_area < 0.10:
        category = "medium"
    else:
        category = "large"

    return relative_area, category

def classify_false_positive(
    pred_idx,
    pred_classes,
    gt_classes,
    ious,
    matches,
    match_iou=0.50,
    background_iou=0.10,
):
    """Assign a diagnostic category to an unmatched prediction."""

    if len(gt_classes) == 0:
        return "background"

    matched_gt = {
        match["gt_idx"] for match in matches.values()
    }

    same_class = pred_classes[pred_idx] == gt_classes
    overlaps = ious[pred_idx]

    for gt_idx in matched_gt:
        if (
            bool(same_class[gt_idx])
            and float(overlaps[gt_idx]) >= match_iou
        ):
            return "duplicate"

    if bool(
        ((~same_class) & (overlaps >= match_iou)).any()
    ):
        return "classification"

    if bool(
        (same_class & (overlaps >= background_iou)).any()
    ):
        return "localization"

    if bool(
        ((~same_class) & (overlaps >= background_iou)).any()
    ):
        return "classification_localization"

    return "background"

def classify_false_negative(
    gt_idx,
    pred_classes,
    gt_classes,
    ious,
    match_iou=0.50,
    background_iou=0.10,
):
    """Assign a diagnostic category to an unmatched object."""

    if len(pred_classes) == 0:
        return "missed"

    same_class = pred_classes == gt_classes[gt_idx]
    overlaps = ious[:, gt_idx]

    if bool(
        (same_class & (overlaps >= match_iou)).any()
    ):
        return "matching_conflict"

    if bool(
        ((~same_class) & (overlaps >= match_iou)).any()
    ):
        return "classification"

    if bool(
        (same_class & (overlaps >= background_iou)).any()
    ):
        return "localization"

    if bool(
        ((~same_class) & (overlaps >= background_iou)).any()
    ):
        return "classification_localization"

    return "missed"
def analyze_images(
    model,
    image_dir,
    label_dir,
    device="cpu",
    limit=None,
):
    """Analyze predictions and annotations on validation images."""

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    image_files = sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    if not image_files:
        raise ValueError("No validation images found.")

    if limit is not None:
        if limit <= 0:
            raise ValueError("Limit must be positive.")

        rng = random.Random(42)

        image_files = sorted(
            rng.sample(
                image_files,
                min(limit, len(image_files)),
            )
        )

    for image_path in image_files:
        relative_path = image_path.relative_to(image_dir)
        label_path = label_dir / relative_path.with_suffix(".txt")

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

    image_rows = []
    gt_rows = []
    pred_rows = []

    class_names = {0: "smoke", 1: "fire"}

    results = model.predict(
        source=(
            str(image_dir)
            if limit is None
            else [str(p) for p in image_files]
        ),
        conf=0.25,
        iou=0.70,
        imgsz=640,
        device=device,
        stream=True,
        verbose=False,
    )

    for index, result in enumerate(results, start=1):
        image_path = Path(result.path).resolve()
        relative_path = image_path.relative_to(
            image_dir.resolve()
        )
        image_name = relative_path.as_posix()

        label_path = (
            label_dir / relative_path.with_suffix(".txt")
        )

        height, width = result.orig_shape

        gt_boxes, gt_classes = load_yolo_labels(
            label_path,
            width,
            height,
        )

        pred_boxes = result.boxes.xyxy.cpu()
        pred_classes = result.boxes.cls.cpu().long()
        pred_conf = result.boxes.conf.cpu()

        matches = match_detections(
            pred_boxes,
            pred_classes,
            pred_conf,
            gt_boxes,
            gt_classes,
        )

        gt_matches = {
            match["gt_idx"]: pred_idx
            for pred_idx, match in matches.items()
        }

        ious = box_iou(pred_boxes, gt_boxes)

        tp = len(matches)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp

        official_fp = count_false_positives(
            pred_boxes,
            pred_classes,
            pred_conf,
            gt_boxes,
            gt_classes,
        )

        if fp != official_fp:
            raise RuntimeError(
                f"FP mismatch for {image_name}: "
                f"{fp} != {official_fp}"
            )

        image_rows.append({
            "image": image_name,
            "width": width,
            "height": height,
            "gt_count": len(gt_boxes),
            "prediction_count": len(pred_boxes),
            "negative_image": len(gt_boxes) == 0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        })

        # Analyze each ground-truth object.
        for gt_idx, box in enumerate(gt_boxes):
            class_id = int(gt_classes[gt_idx])

            relative_area, size = get_object_size(
                box, width, height
            )

            pred_idx = gt_matches.get(gt_idx)
            detected = pred_idx is not None

            if detected:
                error_type = None
                confidence = float(pred_conf[pred_idx])
                matched_iou = matches[pred_idx]["iou"]
            else:
                error_type = classify_false_negative(
                    gt_idx,
                    pred_classes,
                    gt_classes,
                    ious,
                )
                confidence = None
                matched_iou = None

            gt_rows.append({
                "image": image_name,
                "gt_idx": gt_idx,
                "class_id": class_id,
                "class_name": class_names[class_id],
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
                "relative_area": relative_area,
                "object_size": size,
                "status": "TP" if detected else "FN",
                "error_type": error_type,
                "matched_pred_idx": pred_idx,
                "confidence": confidence,
                "matched_iou": matched_iou,
            })

        # Analyze each predicted object.
        for pred_idx, box in enumerate(pred_boxes):
            class_id = int(pred_classes[pred_idx])

            relative_area, size = get_object_size(
                box, width, height
            )

            match = matches.get(pred_idx)
            detected = match is not None

            if detected:
                error_type = None
                matched_gt_idx = match["gt_idx"]
                matched_iou = match["iou"]
            else:
                error_type = classify_false_positive(
                    pred_idx,
                    pred_classes,
                    gt_classes,
                    ious,
                    matches,
                )
                matched_gt_idx = None
                matched_iou = None

            max_iou = (
                float(ious[pred_idx].max())
                if len(gt_boxes) > 0
                else 0.0
            )

            pred_rows.append({
                "image": image_name,
                "pred_idx": pred_idx,
                "class_id": class_id,
                "class_name": class_names[class_id],
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
                "relative_area": relative_area,
                "object_size": size,
                "confidence": float(pred_conf[pred_idx]),
                "status": "TP" if detected else "FP",
                "error_type": error_type,
                "matched_gt_idx": matched_gt_idx,
                "matched_iou": matched_iou,
                "max_iou": max_iou,
                "negative_image": len(gt_boxes) == 0,
            })

        if index % 100 == 0 or index == len(image_files):
            print(
                f"Processed {index}/{len(image_files)} images"
            )

    if len(image_rows) != len(image_files):
        raise RuntimeError(
            f"Expected {len(image_files)} images, "
            f"processed {len(image_rows)}."
        )

    expected_names = {
        p.relative_to(image_dir).as_posix()
        for p in image_files
    }

    actual_names = {
        row["image"] for row in image_rows
    }

    if actual_names != expected_names:
        raise RuntimeError("Processed image set mismatch.")

    return (
        pd.DataFrame(image_rows),
        pd.DataFrame(gt_rows),
        pd.DataFrame(pred_rows),
    )
def aggregate_results(image_df, gt_df, pred_df):
    """Aggregate detection errors by class and object size."""

    def safe_ratio(numerator, denominator):
        return (
            float(numerator / denominator)
            if denominator > 0
            else None
        )

    total_images = len(image_df)
    total_tp = int(image_df["tp"].sum())
    total_fp = int(image_df["fp"].sum())
    total_fn = int(image_df["fn"].sum())

    negative_df = image_df[image_df["negative_image"]]

    negative_fp = int(negative_df["fp"].sum())
    negative_with_fp = int(
        (negative_df["fp"] > 0).sum()
    )

    # Handle subsets without annotations or predictions.
    gt_df = gt_df.reindex(
        columns=list(dict.fromkeys([
            *gt_df.columns,
            "class_name",
            "object_size",
            "status",
            "error_type",
        ]))
    )

    pred_df = pred_df.reindex(
        columns=list(dict.fromkeys([
            *pred_df.columns,
            "class_name",
            "status",
            "error_type",
        ]))
    )

    # Verify consistency between detailed tables.
    if len(gt_df) != total_tp + total_fn:
        raise RuntimeError("Ground-truth count mismatch.")

    if len(pred_df) != total_tp + total_fp:
        raise RuntimeError("Prediction count mismatch.")

    if int((gt_df["status"] == "TP").sum()) != total_tp:
        raise RuntimeError("Ground-truth TP mismatch.")

    if int((pred_df["status"] == "TP").sum()) != total_tp:
        raise RuntimeError("Prediction TP mismatch.")

    summary = {
        "images_evaluated": total_images,
        "ground_truth_objects": len(gt_df),
        "predictions": len(pred_df),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision_at_conf_025": safe_ratio(
            total_tp, total_tp + total_fp
        ),
        "recall_at_conf_025": safe_ratio(
            total_tp, total_tp + total_fn
        ),
        "fp_per_image": safe_ratio(
            total_fp, total_images
        ),
        "negative_images": len(negative_df),
        "negative_images_with_fp": negative_with_fp,
        "negative_image_false_alarm_rate": safe_ratio(
            negative_with_fp, len(negative_df)
        ),
        "fp_on_negative_images": negative_fp,
        "fp_on_positive_images": total_fp - negative_fp,
        "fp_per_negative_image": safe_ratio(
            negative_fp, len(negative_df)
        ),
        "fp_error_types": {
            str(key): int(value)
            for key, value in pred_df.loc[
                pred_df["status"] == "FP", "error_type"
            ].value_counts().items()
        },
        "fn_error_types": {
            str(key): int(value)
            for key, value in gt_df.loc[
                gt_df["status"] == "FN", "error_type"
            ].value_counts().items()
        },
    }

    # Metrics by object class.
    class_rows = []

    for class_name in ["smoke", "fire"]:
        class_gt = gt_df[
            gt_df["class_name"] == class_name
        ]

        class_pred = pred_df[
            pred_df["class_name"] == class_name
        ]

        tp = int((class_gt["status"] == "TP").sum())
        fn = int((class_gt["status"] == "FN").sum())
        fp = int((class_pred["status"] == "FP").sum())

        class_rows.append({
            "class_name": class_name,
            "gt_count": len(class_gt),
            "prediction_count": len(class_pred),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision_at_conf_025": safe_ratio(
                tp, tp + fp
            ),
            "recall_at_conf_025": safe_ratio(
                tp, tp + fn
            ),
            "miss_rate": safe_ratio(
                fn, tp + fn
            ),
        })

    # Recall by ground-truth object size and class.
    size_rows = []

    for class_name in ["all", "smoke", "fire"]:
        for size in ["small", "medium", "large"]:

            subset = gt_df[
                gt_df["object_size"] == size
            ]

            if class_name != "all":
                subset = subset[
                    subset["class_name"] == class_name
                ]

            tp = int((subset["status"] == "TP").sum())
            fn = int((subset["status"] == "FN").sum())

            size_rows.append({
                "class_name": class_name,
                "object_size": size,
                "gt_count": len(subset),
                "tp": tp,
                "fn": fn,
                "recall_at_conf_025": safe_ratio(
                    tp, tp + fn
                ),
                "miss_rate": safe_ratio(
                    fn, tp + fn
                ),
            })

    return (
        summary,
        pd.DataFrame(class_rows),
        pd.DataFrame(size_rows),
    )
def calculate_sha256(path):
    """Calculate checkpoint SHA-256 for reproducibility."""

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Detailed E0 baseline error analysis."
    )

    parser.add_argument(
        "--weights",
        default="models/E0_baseline/weights/best.pt",
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--output",
        default="reports/error_analysis/E0_baseline",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional image limit for a sanity check.",
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]

    weights = (root / args.weights).resolve()
    output_dir = (root / args.output).resolve()

    image_dir = root / "data/model_ready/val/images"
    label_dir = root / "data/model_ready/val/labels"

    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")

    if not image_dir.is_dir():
        parser.error(f"Image directory not found: {image_dir}")

    if not label_dir.is_dir():
        parser.error(f"Label directory not found: {label_dir}")

    if args.limit is not None and args.limit <= 0:
        parser.error("Limit must be positive.")

    if args.limit is not None:
        output_dir = output_dir / f"sanity_check_{args.limit}"

    if output_dir.exists() and any(
            p.is_file() for p in output_dir.iterdir()
    ):
        parser.error(
            f"Output directory already contains files: {output_dir}"
        )

    print("\n=== E0 DETECTION ERROR ANALYSIS ===")
    print(f"Weights: {weights}")
    print("Split: val")
    print(f"Device: {args.device}")
    print("Confidence threshold: 0.25")
    print("NMS IoU: 0.70")
    print("Matching IoU: 0.50")
    print("Diagnostic overlap IoU: 0.10")
    print("Image size: 640")
    print(f"Image limit: {args.limit}")
    print(f"Output: {output_dir}")

    model = YOLO(str(weights))

    image_df, gt_df, pred_df = analyze_images(
        model=model,
        image_dir=image_dir,
        label_dir=label_dir,
        device=args.device,
        limit=args.limit,
    )

    summary, class_df, size_df = aggregate_results(
        image_df,
        gt_df,
        pred_df,
    )

    summary.update({
        "experiment": "E0_baseline",
        "split": "val",
        "test_set_used": False,
        "weights": weights.name,
        "weights_sha256": calculate_sha256(weights),
        "device": args.device,
        "confidence_threshold": 0.25,
        "nms_iou": 0.70,
        "matching_iou": 0.50,
        "diagnostic_overlap_iou": 0.10,
        "imgsz": 640,
        "image_limit": args.limit,
        "analysis_type": (
            "full_validation"
            if args.limit is None
            else "sanity_check"
        ),
        "matching_rule": (
            "class-aware, one-to-one, "
            "descending confidence"
        ),
        "object_size_thresholds": {
            "small": "area < 0.01",
            "medium": "0.01 <= area < 0.10",
            "large": "area >= 0.10",
        },
    })

    if args.limit is None:
        expected_counts = {
            "images_evaluated": 3128,
            "ground_truth_objects": 3820,
            "negative_images": 1399,
        }

        for key, expected in expected_counts.items():
            if summary[key] != expected:
                raise RuntimeError(
                    f"{key}: expected {expected}, "
                    f"got {summary[key]}"
                )

    output_dir.mkdir(parents=True, exist_ok=True)

    image_df.to_csv(
        output_dir / "image_level_errors.csv",
        index=False,
    )

    gt_df.to_csv(
        output_dir / "ground_truth_analysis.csv",
        index=False,
    )

    pred_df.to_csv(
        output_dir / "prediction_analysis.csv",
        index=False,
    )

    class_df.to_csv(
        output_dir / "metrics_by_class.csv",
        index=False,
    )

    size_df.to_csv(
        output_dir / "metrics_by_object_size.csv",
        index=False,
    )

    with (output_dir / "error_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n=== ERROR ANALYSIS SUMMARY ===")
    print(f"Images: {summary['images_evaluated']}")
    print(f"Ground truth: {summary['ground_truth_objects']}")
    print(f"TP: {summary['tp']}")
    print(f"FP: {summary['fp']}")
    print(f"FN: {summary['fn']}")
    print(f"FP/image: {summary['fp_per_image']:.6f}")

    print("\n--- Metrics by class ---")
    print(class_df.to_string(index=False))

    print("\n--- Metrics by object size ---")
    print(size_df.to_string(index=False))

    print(f"\nResults saved to: {output_dir}")
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()