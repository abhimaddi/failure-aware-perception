
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
)

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "outputs/features"
MODEL_DIR = ROOT / "outputs/models"
METRIC_DIR = ROOT / "outputs/metrics"

SEED = 42

BUDGETS = [
    0.0, 0.05, 0.10, 0.20,
    0.30, 0.40, 0.50, 0.75, 1.0
]


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_data(split):

    data = pd.read_csv(
        FEATURE_DIR / f"{split}_features.csv"
    )

    # Use the original training feature schema.
    training_summary = load_json(
        METRIC_DIR / "router_training_summary.json"
    )

    columns = training_summary["features"]

    X = data[columns].to_numpy(dtype=float)

    assert np.isfinite(X).all()
    assert data["image_id"].is_unique

    return data, columns, X


def select_top_k(scores, budget):

    k = int(np.floor(len(scores) * budget))

    ranked = np.argsort(
        -np.asarray(scores),
        kind="stable"
    )

    return ranked[:k]


def evaluate_selection(data, selected):

    gains = data["signed_gain"].to_numpy()
    gt = int(data["ground_truth"].sum())
    small_tp = int(data["small_tp"].sum())

    net_gain = int(gains[selected].sum())
    adaptive_tp = small_tp + net_gain

    positive = int((gains[selected] > 0).sum())
    negative = int((gains[selected] < 0).sum())
    neutral = int((gains[selected] == 0).sum())

    return {
        "selected_images": len(selected),
        "escalation_fraction": (
            len(selected) / len(data)
        ),
        "matched_objects": adaptive_tp,
        "net_gain": net_gain,
        "recall": adaptive_tp / gt,
        "positive_escalations": positive,
        "negative_escalations": negative,
        "neutral_escalations": neutral,
        "precision_at_budget": (
            positive / len(selected)
            if len(selected)
            else 0.0
        ),
    }


def evaluate_ranking(data, scores, budget):

    selected = select_top_k(scores, budget)

    return evaluate_selection(data, selected)


def evaluate_random(data, budget, repetitions=1000):

    rng = np.random.default_rng(SEED)

    k = int(np.floor(len(data) * budget))

    recalls = []
    net_gains = []

    for _ in range(repetitions):

        selected = rng.choice(
            len(data),
            size=k,
            replace=False
        )

        result = evaluate_selection(
            data, selected
        )

        recalls.append(result["recall"])
        net_gains.append(result["net_gain"])

    return {
        "recall": float(np.mean(recalls)),
        "std": float(np.std(recalls)),
        "mean_net_gain": float(
            np.mean(net_gains)
        ),
        "p025": float(
            np.percentile(recalls, 2.5)
        ),
        "p975": float(
            np.percentile(recalls, 97.5)
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    args = parser.parse_args()

    data, columns, X = load_data(args.split)

    logistic = joblib.load(
        MODEL_DIR / "logistic_router.joblib"
    )

    ridge = joblib.load(
        MODEL_DIR / "ridge_router.joblib"
    )

    y_binary = data["positive_gain"].to_numpy()
    y_gain = data["signed_gain"].to_numpy()

    scores = {
        "confidence": (
            1.0 - data["confidence_max"].to_numpy()
        ),
        "logistic": (
            logistic.predict_proba(X)[:, 1]
        ),
        "ridge": ridge.predict(X),
        "oracle": y_gain.astype(float),
    }

    gt = int(data["ground_truth"].sum())

    small_recall = (
        data["small_tp"].sum() / gt
    )

    large_recall = (
        data["large_tp"].sum() / gt
    )

    print("=" * 70)
    print("INDEPENDENT ADAPTIVE ROUTING EVALUATION")
    print("=" * 70)

    print(f"Split: {args.split}")
    print(f"Images: {len(data)}")
    print(f"Ground-truth objects: {gt}")
    print(f"Positive-gain images: {y_binary.sum()}")
    print(f"Features: {len(columns)}")

    print("\n=== BASELINE PERFORMANCE ===")

    print(f"Small only: {small_recall:.4%}")
    print(f"Large only: {large_recall:.4%}")

    predictive_metrics = {}

    print("\n=== ROUTER PREDICTIVE PERFORMANCE ===")

    for name in ["confidence", "logistic", "ridge"]:

        values = scores[name]

        if len(np.unique(y_binary)) == 2:

            ap = average_precision_score(
                y_binary, values
            )

            auc = roc_auc_score(
                y_binary, values
            )

        else:
            ap = None
            auc = None

        predictive_metrics[name] = {
            "average_precision": ap,
            "auroc": auc,
        }

        print(
            f"{name:12s} "
            f"AP={ap} "
            f"AUROC={auc}"
        )

    predictive_metrics["ridge"]["mae"] = float(
        mean_absolute_error(
            y_gain, scores["ridge"]
        )
    )

    predictive_metrics["ridge"]["rmse"] = float(
        np.sqrt(
            mean_squared_error(
                y_gain, scores["ridge"]
            )
        )
    )

    print("\n=== FIXED-BUDGET ROUTING ===")

    print(
        f"{'Budget':>8}"
        f"{'Random':>11}"
        f"{'Confidence':>13}"
        f"{'Logistic':>11}"
        f"{'Ridge':>11}"
        f"{'Oracle':>11}"
    )

    results = []

    for budget in BUDGETS:

        row = {
            "budget": budget,
            "random": evaluate_random(
                data, budget
            ),
        }

        for name, values in scores.items():

            row[name] = evaluate_ranking(
                data, values, budget
            )

        results.append(row)

        print(
            f"{budget:>8.0%}"
            f"{row['random']['recall']:>11.2%}"
            f"{row['confidence']['recall']:>13.2%}"
            f"{row['logistic']['recall']:>11.2%}"
            f"{row['ridge']['recall']:>11.2%}"
            f"{row['oracle']['recall']:>11.2%}"
        )

    print("\n=== DETAILED RIDGE RESULTS ===")

    for row in results:

        ridge_result = row["ridge"]

        print(
            f"Budget={row['budget']:>4.0%} | "
            f"Gain={ridge_result['net_gain']:+4d} | "
            f"Positive="
            f"{ridge_result['positive_escalations']:3d} | "
            f"Negative="
            f"{ridge_result['negative_escalations']:3d} | "
            f"Neutral="
            f"{ridge_result['neutral_escalations']:3d}"
        )

    score_table = pd.DataFrame({
        "image_id": data["image_id"],
        "group_id": data["group_id"],
        "ground_truth": data["ground_truth"],
        "small_tp": data["small_tp"],
        "large_tp": data["large_tp"],
        "signed_gain": y_gain,
        "positive_gain": y_binary,
        "confidence_score": scores["confidence"],
        "logistic_score": scores["logistic"],
        "ridge_score": scores["ridge"],
    })

    score_table.to_csv(
        METRIC_DIR
        / f"{args.split}_router_scores.csv",
        index=False
    )

    report = {
        "split": args.split,
        "images": len(data),
        "ground_truth_objects": gt,
        "positive_gain_prevalence": float(
            y_binary.mean()
        ),
        "small_recall": float(small_recall),
        "large_recall": float(large_recall),
        "predictive_metrics": predictive_metrics,
        "routing_results": results,
    }

    output_path = (
        METRIC_DIR
        / f"{args.split}_routing_results.json"
    )

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved: {output_path}")
    print("Independent evaluation complete.")


if __name__ == "__main__":
    main()
