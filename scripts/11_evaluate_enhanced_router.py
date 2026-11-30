
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "outputs/features"
EMBED_DIR = ROOT / "outputs/embeddings"
METRIC_DIR = ROOT / "outputs/metrics"
MODEL_DIR = ROOT / "outputs/models"
V2_DIR = ROOT / "outputs/v2"

SEED = 42

BUDGETS = [
    0.0, 0.05, 0.10, 0.20,
    0.30, 0.40, 0.50, 0.75, 1.0
]


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_test_data():

    handcrafted = pd.read_csv(
        FEATURE_DIR / "test_features.csv"
    )

    latent = pd.read_csv(
        EMBED_DIR / "test_embeddings.csv"
    )

    assert handcrafted["image_id"].is_unique
    assert latent["image_id"].is_unique

    assert set(handcrafted["image_id"]) == set(
        latent["image_id"]
    )

    data = handcrafted.merge(
        latent,
        on="image_id",
        validate="one_to_one",
        suffixes=("", "_embedding"),
    )

    assert (
        data["group_id"].astype(str)
        == data["group_id_embedding"].astype(str)
    ).all()

    return data.drop(
        columns=["group_id_embedding"]
    )


def evaluate(data, scores, budget):

    k = int(
        np.floor(len(data) * budget)
    )

    selected = np.argsort(
        -np.asarray(scores),
        kind="stable"
    )[:k]

    gains = data["signed_gain"].to_numpy()

    gt = int(data["ground_truth"].sum())

    small_tp = int(data["small_tp"].sum())

    net_gain = int(
        gains[selected].sum()
    )

    matched = small_tp + net_gain

    return {
        "budget": budget,
        "selected_images": k,
        "escalation_fraction": k / len(data),
        "matched_objects": matched,
        "recall": matched / gt,
        "net_gain": net_gain,
        "positive_escalations": int(
            (gains[selected] > 0).sum()
        ),
        "negative_escalations": int(
            (gains[selected] < 0).sum()
        ),
        "neutral_escalations": int(
            (gains[selected] == 0).sum()
        ),
    }


def random_baseline(data, budget):

    rng = np.random.default_rng(SEED)

    recalls = [
        evaluate(
            data,
            rng.random(len(data)),
            budget
        )["recall"]
        for _ in range(1000)
    ]

    return {
        "recall": float(np.mean(recalls)),
        "std": float(np.std(recalls)),
    }


def main():

    data = load_test_data()

    training_summary = load_json(
        METRIC_DIR
        / "router_training_summary.json"
    )

    v2_summary = load_json(
        V2_DIR / "ablation_results.json"
    )

    handcrafted_columns = (
        training_summary["features"]
    )

    v1 = joblib.load(
        MODEL_DIR / "ridge_router.joblib"
    )

    v2 = joblib.load(
        V2_DIR / "enhanced_router.joblib"
    )

    y_binary = data[
        "positive_gain"
    ].to_numpy()

    y_gain = data[
        "signed_gain"
    ].to_numpy()

    scores = {
        "confidence": (
            1.0
            - data["confidence_max"].to_numpy()
        ),

        "v1": v1.predict(
            data[handcrafted_columns]
            .to_numpy(dtype=float)
        ),

        "v2": v2.predict(data),

        "oracle": y_gain.astype(float),
    }

    gt = int(data["ground_truth"].sum())

    small_recall = (
        data["small_tp"].sum() / gt
    )

    large_recall = (
        data["large_tp"].sum() / gt
    )

    selected_experiment = (
        v2_summary["selected_experiment"]
    )

    print("=" * 75)
    print("VERSION 2: EXPLORATORY TEST EVALUATION")
    print("=" * 75)

    print(f"Images: {len(data)}")
    print(f"Ground-truth objects: {gt}")

    print(
        "Selected representation:",
        selected_experiment["name"]
    )

    print(
        "Selected alpha:",
        selected_experiment["selected_alpha"]
    )

    print(f"\nSmall only: {small_recall:.4%}")
    print(f"Large only: {large_recall:.4%}")

    print("\n=== PREDICTIVE PERFORMANCE ===")

    predictive_metrics = {}

    for name in ["confidence", "v1", "v2"]:

        auc = roc_auc_score(
            y_binary,
            scores[name]
        )

        ap = average_precision_score(
            y_binary,
            scores[name]
        )

        predictive_metrics[name] = {
            "auroc": float(auc),
            "average_precision": float(ap),
        }

        print(
            f"{name:12s} "
            f"AUROC={auc:.4f} "
            f"AP={ap:.4f}"
        )

    print("\n=== ROUTING PERFORMANCE ===")

    print(
        f"{'Budget':>8}"
        f"{'Random':>12}"
        f"{'Confidence':>13}"
        f"{'V1':>12}"
        f"{'V2':>12}"
        f"{'Oracle':>12}"
    )

    results = []

    for budget in BUDGETS:

        row = {
            "budget": budget,
            "random": random_baseline(
                data, budget
            ),
        }

        for name, values in scores.items():

            row[name] = evaluate(
                data,
                values,
                budget
            )

        results.append(row)

        print(
            f"{budget:>8.0%}"
            f"{row['random']['recall']:>12.2%}"
            f"{row['confidence']['recall']:>13.2%}"
            f"{row['v1']['recall']:>12.2%}"
            f"{row['v2']['recall']:>12.2%}"
            f"{row['oracle']['recall']:>12.2%}"
        )

    print("\n=== DETAILED V2 RESULTS ===")

    for row in results:

        result = row["v2"]

        print(
            f"Budget={row['budget']:>4.0%} | "
            f"Matched={result['matched_objects']:3d} | "
            f"Gain={result['net_gain']:+3d} | "
            f"Positive="
            f"{result['positive_escalations']:3d} | "
            f"Negative="
            f"{result['negative_escalations']:3d}"
        )

    score_table = data[[
        "image_id",
        "group_id",
        "ground_truth",
        "small_tp",
        "large_tp",
        "signed_gain",
        "positive_gain",
    ]].copy()

    for name, values in scores.items():

        score_table[f"{name}_score"] = values

    score_table.to_csv(
        V2_DIR / "test_router_scores.csv",
        index=False
    )

    report = {
        "evaluation_type": "exploratory",
        "test_previously_examined": True,
        "images": len(data),
        "ground_truth_objects": gt,
        "representation": (
            selected_experiment["name"]
        ),
        "alpha": (
            selected_experiment["selected_alpha"]
        ),
        "small_recall": float(small_recall),
        "large_recall": float(large_recall),
        "predictive_metrics": predictive_metrics,
        "routing_results": results,
    }

    with open(
        V2_DIR / "test_results.json", "w"
    ) as f:

        json.dump(report, f, indent=2)

    print(f"\nResults saved to: {V2_DIR}")
    print("Enhanced router evaluation complete.")


if __name__ == "__main__":
    main()
