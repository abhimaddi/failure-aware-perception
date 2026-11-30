
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
PRED_DIR = ROOT / "outputs/predictions"
OUTPUT_DIR = ROOT / "outputs/metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_predictions(path):
    records = {}

    with open(path, "r") as f:
        for line in f:
            record = json.loads(line)
            image_id = record["image_id"]

            if image_id in records:
                raise ValueError(
                    f"Duplicate image ID: {image_id}"
                )

            records[image_id] = record

    return records


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def compute_iou_matrix(gt_boxes, pred_boxes):
    gt = np.asarray(
        gt_boxes, dtype=np.float64
    ).reshape(-1, 4)

    pred = np.asarray(
        pred_boxes, dtype=np.float64
    ).reshape(-1, 4)

    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)))

    top_left = np.maximum(
        gt[:, None, :2],
        pred[None, :, :2]
    )

    bottom_right = np.minimum(
        gt[:, None, 2:],
        pred[None, :, 2:]
    )

    intersection_wh = np.maximum(
        bottom_right - top_left, 0
    )

    intersection = (
        intersection_wh[..., 0]
        * intersection_wh[..., 1]
    )

    gt_wh = np.maximum(
        gt[:, 2:] - gt[:, :2], 0
    )

    pred_wh = np.maximum(
        pred[:, 2:] - pred[:, :2], 0
    )

    gt_area = gt_wh[:, 0] * gt_wh[:, 1]
    pred_area = pred_wh[:, 0] * pred_wh[:, 1]

    union = (
        gt_area[:, None]
        + pred_area[None, :]
        - intersection
    )

    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )


def match_detections(
    objects,
    predictions,
    iou_threshold=0.5,
    class_aware=False,
):
    if class_aware:
        objects = [
            obj for obj in objects
            if obj["coco_class_id"] is not None
        ]

    if not objects or not predictions:
        return set()

    gt_boxes = [
        obj["bbox_xyxy"] for obj in objects
    ]

    pred_boxes = [
        pred["bbox_xyxy"]
        for pred in predictions
    ]

    ious = compute_iou_matrix(
        gt_boxes, pred_boxes
    )

    valid = ious >= iou_threshold

    if class_aware:
        gt_classes = np.array([
            obj["coco_class_id"]
            for obj in objects
        ])

        pred_classes = np.array([
            pred["class_id"]
            for pred in predictions
        ])

        valid &= (
            gt_classes[:, None]
            == pred_classes[None, :]
        )

    # Prioritize the number of valid matches.
    # Use IoU to break ties.
    bonus = min(len(objects), len(predictions)) + 1

    weights = np.where(
        valid,
        bonus + ious,
        0.0
    )

    gt_indices, pred_indices = (
        linear_sum_assignment(-weights)
    )

    matched_ids = set()

    for g, p in zip(gt_indices, pred_indices):
        if valid[g, p]:
            matched_ids.add(
                objects[g]["annotation_id"]
            )

    return matched_ids


def filter_predictions(record, confidence):
    return [
        pred for pred in record["predictions"]
        if pred["score"] >= confidence
    ]


def safe_divide(numerator, denominator):
    if denominator == 0:
        return None

    return numerator / denominator


def evaluate(
    dataset,
    small_cache,
    large_cache,
    confidence,
    iou_threshold,
    class_aware=False,
):
    totals = Counter()
    per_category = defaultdict(Counter)
    image_results = []

    expected_ids = {
        record["image_id"]
        for record in dataset
    }

    assert set(small_cache) == expected_ids
    assert set(large_cache) == expected_ids

    for record in dataset:
        image_id = record["image_id"]

        objects = record["objects"]

        if class_aware:
            objects = [
                obj for obj in objects
                if obj["coco_class_id"] is not None
            ]

        small_preds = filter_predictions(
            small_cache[image_id],
            confidence
        )

        large_preds = filter_predictions(
            large_cache[image_id],
            confidence
        )

        small_matches = match_detections(
            objects,
            small_preds,
            iou_threshold,
            class_aware
        )

        large_matches = match_detections(
            objects,
            large_preds,
            iou_threshold,
            class_aware
        )

        gt_ids = {
            obj["annotation_id"]
            for obj in objects
        }

        both = small_matches & large_matches
        recovered = large_matches - small_matches
        lost = small_matches - large_matches

        neither = gt_ids - (
            small_matches | large_matches
        )

        gain = (
            len(large_matches)
            - len(small_matches)
        )

        totals["ground_truth"] += len(objects)
        totals["small_tp"] += len(small_matches)
        totals["large_tp"] += len(large_matches)
        totals["both_detect"] += len(both)
        totals["recovered"] += len(recovered)
        totals["lost"] += len(lost)
        totals["both_miss"] += len(neither)

        totals["small_predictions"] += len(
            small_preds
        )

        totals["large_predictions"] += len(
            large_preds
        )

        for obj in objects:
            annotation_id = obj["annotation_id"]
            category = obj["category_name"]

            stats = per_category[category]

            stats["ground_truth"] += 1

            stats["small_tp"] += int(
                annotation_id in small_matches
            )

            stats["large_tp"] += int(
                annotation_id in large_matches
            )

            stats["recovered"] += int(
                annotation_id in recovered
            )

            stats["lost"] += int(
                annotation_id in lost
            )

        image_results.append({
            "image_id": image_id,
            "file_name": record["file_name"],
            "group_id": record["group_id"],
            "ground_truth": len(objects),
            "small_tp": len(small_matches),
            "large_tp": len(large_matches),
            "small_predictions": len(small_preds),
            "large_predictions": len(large_preds),
            "recovered_objects": len(recovered),
            "lost_objects": len(lost),
            "signed_gain": gain,
            "positive_gain": int(gain > 0),
            "small_matched_ids": sorted(
                small_matches
            ),
            "large_matched_ids": sorted(
                large_matches
            ),
        })

    gt = totals["ground_truth"]

    gains = np.array([
        row["signed_gain"]
        for row in image_results
    ])

    oracle = (
        totals["small_tp"]
        + int(np.maximum(gains, 0).sum())
    )

    summary = {
        "class_aware": class_aware,
        "confidence_threshold": confidence,
        "iou_threshold": iou_threshold,
        "images": len(dataset),
        "ground_truth_objects": gt,
        "small_tp": totals["small_tp"],
        "large_tp": totals["large_tp"],
        "small_recall": safe_divide(
            totals["small_tp"], gt
        ),
        "large_recall": safe_divide(
            totals["large_tp"], gt
        ),
        "both_detect": totals["both_detect"],
        "recovered_objects": totals["recovered"],
        "lost_objects": totals["lost"],
        "both_miss": totals["both_miss"],
        "small_predictions": totals[
            "small_predictions"
        ],
        "large_predictions": totals[
            "large_predictions"
        ],
        "positive_gain_images": int(
            (gains > 0).sum()
        ),
        "zero_gain_images": int(
            (gains == 0).sum()
        ),
        "negative_gain_images": int(
            (gains < 0).sum()
        ),
        "mean_signed_gain": float(gains.mean()),
        "oracle_image_selection_recall": (
            safe_divide(oracle, gt)
        ),
        "oracle_escalation_fraction": float(
            (gains > 0).mean()
        ),
    }

    category_results = {}

    for category, stats in per_category.items():
        category_results[category] = {
            **dict(stats),
            "small_recall": safe_divide(
                stats["small_tp"],
                stats["ground_truth"]
            ),
            "large_recall": safe_divide(
                stats["large_tp"],
                stats["ground_truth"]
            ),
        }

    return summary, image_results, category_results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.5
    )

    args = parser.parse_args()

    dataset = load_json(
        DATA_DIR / f"{args.split}.json"
    )

    small_cache = load_predictions(
        PRED_DIR
        / f"{args.split}_yolo11n.jsonl"
    )

    large_cache = load_predictions(
        PRED_DIR
        / f"{args.split}_yolo11l.jsonl"
    )

    for class_aware in [False, True]:

        mode = (
            "class_aware"
            if class_aware
            else "class_agnostic"
        )

        summary, images, categories = evaluate(
            dataset,
            small_cache,
            large_cache,
            args.confidence,
            args.iou,
            class_aware
        )

        print("\n" + "=" * 60)
        print(mode.upper())
        print("=" * 60)
        print(json.dumps(summary, indent=2))

        print("\n=== TOP CATEGORY RESULTS ===")

        sorted_categories = sorted(
            categories.items(),
            key=lambda item: item[1]["ground_truth"],
            reverse=True
        )

        for category, stats in sorted_categories[:10]:
            print(
                f"{category:25s} "
                f"GT={stats['ground_truth']:4d} "
                f"Small={stats['small_recall']:7.2%} "
                f"Large={stats['large_recall']:7.2%}"
            )

        prefix = f"{args.split}_{mode}"

        save_json(
            summary,
            OUTPUT_DIR / f"{prefix}_summary.json"
        )

        save_json(
            images,
            OUTPUT_DIR / f"{prefix}_images.json"
        )

        save_json(
            categories,
            OUTPUT_DIR / f"{prefix}_categories.json"
        )

    print("\nBaseline evaluation complete.")


if __name__ == "__main__":
    main()
