
import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PRED_DIR = ROOT / "outputs/predictions"
METRIC_DIR = ROOT / "outputs/metrics"
OUTPUT_DIR = ROOT / "outputs/features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [
    0.01, 0.05, 0.10, 0.15,
    0.25, 0.50, 0.75
]


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def add_statistics(features, prefix, values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        for suffix in [
            "mean", "std", "min",
            "max", "q25", "median", "q75"
        ]:
            features[f"{prefix}_{suffix}"] = 0.0

        return

    features[f"{prefix}_mean"] = float(
        values.mean()
    )

    features[f"{prefix}_std"] = float(
        values.std()
    )

    features[f"{prefix}_min"] = float(
        values.min()
    )

    features[f"{prefix}_max"] = float(
        values.max()
    )

    features[f"{prefix}_q25"] = float(
        np.percentile(values, 25)
    )

    features[f"{prefix}_median"] = float(
        np.median(values)
    )

    features[f"{prefix}_q75"] = float(
        np.percentile(values, 75)
    )


def extract_features(record):
    predictions = record["predictions"]

    width = record["image_width"]
    height = record["image_height"]

    scores = np.array([
        pred["score"]
        for pred in predictions
    ], dtype=float)

    features = {
        "image_id": record["image_id"],
        "total_candidates": len(predictions),
    }

    # Detection counts across confidence thresholds.
    for threshold in THRESHOLDS:
        suffix = f"{int(threshold * 100):02d}"

        features[f"count_conf_{suffix}"] = int(
            (scores >= threshold).sum()
        )

    add_statistics(
        features, "confidence", scores
    )

    features["low_confidence_fraction"] = (
        float((scores < 0.25).mean())
        if len(scores)
        else 0.0
    )

    features["very_low_confidence_fraction"] = (
        float((scores < 0.10).mean())
        if len(scores)
        else 0.0
    )

    # Geometry normalized to the original image size.
    areas = []
    aspect_ratios = []
    centers_x = []
    centers_y = []

    for pred in predictions:
        x1, y1, x2, y2 = pred["bbox_xyxy"]

        box_width = max(x2 - x1, 0)
        box_height = max(y2 - y1, 0)

        area = (
            box_width * box_height
            / max(width * height, 1)
        )

        areas.append(area)

        aspect_ratios.append(
            box_width / max(box_height, 1e-6)
        )

        centers_x.append(
            (x1 + x2) / (2 * width)
        )

        centers_y.append(
            (y1 + y2) / (2 * height)
        )

    add_statistics(features, "area", areas)

    add_statistics(
        features, "aspect_ratio", aspect_ratios
    )

    add_statistics(
        features, "center_x", centers_x
    )

    add_statistics(
        features, "center_y", centers_y
    )

    areas = np.asarray(areas)

    features["small_box_fraction"] = (
        float((areas < 0.01).mean())
        if len(areas)
        else 0.0
    )

    features["tiny_box_fraction"] = (
        float((areas < 0.001).mean())
        if len(areas)
        else 0.0
    )

    # Distribution of predicted object classes.
    class_counts = Counter(
        pred["class_id"]
        for pred in predictions
    )

    features["unique_classes"] = len(class_counts)

    if class_counts:
        probabilities = np.array(
            list(class_counts.values()),
            dtype=float
        )

        probabilities /= probabilities.sum()

        features["class_entropy"] = float(
            -(probabilities * np.log(probabilities)).sum()
        )

        features["dominant_class_fraction"] = float(
            probabilities.max()
        )

    else:
        features["class_entropy"] = 0.0
        features["dominant_class_fraction"] = 0.0

    # Road-scene classes that may help predict
    # complementary detector behavior.
    relevant_classes = {
        "person": 0,
        "bicycle": 1,
        "car": 2,
        "motorcycle": 3,
        "bus": 5,
        "truck": 7,
        "traffic_light": 9,
        "stop_sign": 11,
    }

    for name, class_id in relevant_classes.items():
        features[f"class_count_{name}"] = (
            class_counts[class_id]
        )

    return features


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train"
    )

    args = parser.parse_args()

    predictions = load_jsonl(
        PRED_DIR / f"{args.split}_yolo11n.jsonl"
    )

    summary = load_json(
        METRIC_DIR
        / f"{args.split}_class_agnostic_summary.json"
    )

    assert summary["confidence_threshold"] == 0.25
    assert summary["iou_threshold"] == 0.5

    outcomes = load_json(
        METRIC_DIR
        / f"{args.split}_class_agnostic_images.json"
    )

    feature_rows = [
        extract_features(record)
        for record in predictions
    ]

    features = pd.DataFrame(feature_rows)

    # Outcomes are training targets and evaluation
    # metadata, never router input features.
    target_columns = [
        "image_id",
        "group_id",
        "ground_truth",
        "small_tp",
        "large_tp",
        "signed_gain",
        "positive_gain",
    ]

    targets = pd.DataFrame(outcomes)[target_columns]

    assert features["image_id"].is_unique
    assert targets["image_id"].is_unique

    assert set(features["image_id"]) == set(
        targets["image_id"]
    )

    assert len(features) == summary["images"]

    feature_columns = [
        col for col in features.columns
        if col != "image_id"
    ]

    dataset = features.merge(
        targets,
        on="image_id",
        how="inner",
        validate="one_to_one"
    )

    assert len(dataset) == len(features)

    assert np.isfinite(
        dataset[feature_columns].to_numpy()
    ).all()

    output_path = (
        OUTPUT_DIR / f"{args.split}_features.csv"
    )

    dataset.to_csv(output_path, index=False)

    with open(
        OUTPUT_DIR / "feature_columns.json", "w"
    ) as f:
        json.dump(feature_columns, f, indent=2)

    print("=" * 60)
    print("ROUTER FEATURE EXTRACTION")
    print("=" * 60)

    print(f"Split: {args.split}")
    print(f"Images: {len(dataset)}")
    print(f"Input features: {len(feature_columns)}")

    print("\n=== TARGET DISTRIBUTION ===")

    print(
        dataset["positive_gain"]
        .value_counts()
        .sort_index()
    )

    print("\n=== SIGNED GAIN DISTRIBUTION ===")

    print(
        dataset["signed_gain"]
        .value_counts()
        .sort_index()
    )

    print("\n=== FEATURE PREVIEW ===")

    print(
        dataset[feature_columns]
        .head()
        .to_string()
    )

    print(f"\nSaved: {output_path}")
    print("Feature extraction complete.")


if __name__ == "__main__":
    main()
