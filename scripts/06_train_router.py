
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LogisticRegression,
    Ridge,
)

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

BUDGETS = [
    0.05, 0.10, 0.20,
    0.30, 0.40, 0.50
]


def load_data():
    data = pd.read_csv(
        FEATURE_DIR / "train_features.csv"
    )

    with open(
        FEATURE_DIR / "feature_columns.json", "r"
    ) as f:
        columns = json.load(f)

    # Explicit allowlist prevents target leakage.
    forbidden = {
        "image_id",
        "group_id",
        "ground_truth",
        "small_tp",
        "large_tp",
        "signed_gain",
        "positive_gain",
    }

    assert forbidden.isdisjoint(columns)

    X = data[columns].to_numpy(dtype=float)

    y_binary = data["positive_gain"].to_numpy()
    y_gain = data["signed_gain"].to_numpy()

    groups = data["group_id"].to_numpy()

    assert np.isfinite(X).all()

    return data, columns, X, y_binary, y_gain, groups


def select_top_k(scores, budget):
    n = len(scores)

    k = int(np.floor(n * budget))

    # Stable sorting makes tied scores reproducible.
    ranked = np.argsort(
        -np.asarray(scores),
        kind="stable"
    )

    return ranked[:k]


def evaluate_ranking(scores, data, budget):
    selected = select_top_k(scores, budget)

    gains = data["signed_gain"].to_numpy()

    small_tp = int(data["small_tp"].sum())
    ground_truth = int(data["ground_truth"].sum())

    selected_gain = int(
        gains[selected].sum()
    )

    adaptive_tp = small_tp + selected_gain

    positive_selected = int(
        (gains[selected] > 0).sum()
    )

    negative_selected = int(
        (gains[selected] < 0).sum()
    )

    return {
        "budget": budget,
        "selected_images": len(selected),
        "actual_escalation_fraction": (
            len(selected) / len(data)
        ),
        "net_gain": selected_gain,
        "recall": adaptive_tp / ground_truth,
        "positive_selected": positive_selected,
        "negative_selected": negative_selected,
        "precision_at_budget": (
            positive_selected / len(selected)
            if len(selected)
            else 0.0
        ),
    }


def ranking_objective(scores, data):
    # Development objective: average net gain
    # over several practical escalation budgets.
    gains = [
        evaluate_ranking(
            scores, data, budget
        )["net_gain"]
        for budget in BUDGETS
    ]

    return float(np.mean(gains))


def confidence_baseline(data):
    # Lower maximum confidence indicates
    # greater detection uncertainty.
    return 1.0 - data[
        "confidence_max"
    ].to_numpy()


def create_logistic(C):
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                C=C,
                class_weight="balanced",
                max_iter=3000,
                random_state=SEED,
            )
        ),
    ])


def create_ridge(alpha):
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            Ridge(alpha=alpha)
        ),
    ])


def tune_logistic(X, y, data, splits):
    best = None

    print("\n=== LOGISTIC REGRESSION ===")

    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:

        model = create_logistic(C)

        probabilities = cross_val_predict(
            model,
            X,
            y,
            cv=splits,
            method="predict_proba",
        )[:, 1]

        ap = average_precision_score(
            y, probabilities
        )

        auc = roc_auc_score(
            y, probabilities
        )

        objective = ranking_objective(
            probabilities, data
        )

        result = {
            "C": C,
            "average_precision": float(ap),
            "auroc": float(auc),
            "ranking_objective": objective,
            "scores": probabilities,
        }

        print(
            f"C={C:<6} "
            f"AP={ap:.4f} "
            f"AUROC={auc:.4f} "
            f"Mean gain={objective:.2f}"
        )

        if (
            best is None
            or objective > best["ranking_objective"]
        ):
            best = result

    final_model = create_logistic(best["C"])
    final_model.fit(X, y)

    return final_model, best


def tune_ridge(X, y, data, splits):
    best = None

    print("\n=== RIDGE REGRESSION ===")

    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:

        model = create_ridge(alpha)

        scores = cross_val_predict(
            model,
            X,
            y,
            cv=splits,
            method="predict",
        )

        mae = mean_absolute_error(y, scores)

        rmse = np.sqrt(
            mean_squared_error(y, scores)
        )

        objective = ranking_objective(
            scores, data
        )

        result = {
            "alpha": alpha,
            "mae": float(mae),
            "rmse": float(rmse),
            "ranking_objective": objective,
            "scores": scores,
        }

        print(
            f"alpha={alpha:<7} "
            f"MAE={mae:.4f} "
            f"RMSE={rmse:.4f} "
            f"Mean gain={objective:.2f}"
        )

        if (
            best is None
            or objective > best["ranking_objective"]
        ):
            best = result

    final_model = create_ridge(best["alpha"])
    final_model.fit(X, y)

    return final_model, best


def random_routing(data, budget, repetitions=100):
    rng = np.random.default_rng(SEED)

    results = []

    for _ in range(repetitions):

        scores = rng.random(len(data))

        result = evaluate_ranking(
            scores, data, budget
        )

        results.append(result["recall"])

    return {
        "recall": float(np.mean(results)),
        "std": float(np.std(results)),
    }


def main():
    (
        data,
        feature_columns,
        X,
        y_binary,
        y_gain,
        groups,
    ) = load_data()

    print("=" * 60)
    print("FAILURE-AWARE ROUTER TRAINING")
    print("=" * 60)

    print(f"Training images: {len(data)}")
    print(f"Features: {X.shape[1]}")
    print(f"Groups: {len(set(groups))}")
    print(f"Positive examples: {y_binary.sum()}")

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(
        cv.split(X, y_binary, groups)
    )

    print("\n=== CROSS-VALIDATION FOLDS ===")

    for fold, (train_idx, val_idx) in enumerate(
        splits, start=1
    ):

        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])

        assert train_groups.isdisjoint(val_groups)

        print(
            f"Fold {fold}: "
            f"train={len(train_idx)}, "
            f"val={len(val_idx)}, "
            f"train positives="
            f"{y_binary[train_idx].sum()}, "
            f"val positives="
            f"{y_binary[val_idx].sum()}"
        )

    logistic, logistic_result = tune_logistic(
        X, y_binary, data, splits
    )

    ridge, ridge_result = tune_ridge(
        X, y_gain, data, splits
    )

    scores = {
        "confidence": confidence_baseline(data),
        "logistic": logistic_result["scores"],
        "ridge": ridge_result["scores"],
        "oracle": y_gain.astype(float),
    }

    ground_truth = data["ground_truth"].sum()

    small_recall = (
        data["small_tp"].sum()
        / ground_truth
    )

    large_recall = (
        data["large_tp"].sum()
        / ground_truth
    )

    print("\n=== BASELINE RECALL ===")
    print(f"Small only: {small_recall:.4%}")
    print(f"Large only: {large_recall:.4%}")

    print("\n=== OUT-OF-FOLD ROUTING RESULTS ===")

    print(
        f"{'Budget':>8} "
        f"{'Random':>10} "
        f"{'Confidence':>12} "
        f"{'Logistic':>10} "
        f"{'Ridge':>10} "
        f"{'Oracle':>10}"
    )

    routing_results = []

    for budget in BUDGETS:

        row = {
            "budget": budget,
            "random": random_routing(data, budget),
        }

        for name, values in scores.items():

            row[name] = evaluate_ranking(
                values, data, budget
            )

        routing_results.append(row)

        print(
            f"{budget:>8.0%} "
            f"{row['random']['recall']:>10.2%} "
            f"{row['confidence']['recall']:>12.2%} "
            f"{row['logistic']['recall']:>10.2%} "
            f"{row['ridge']['recall']:>10.2%} "
            f"{row['oracle']['recall']:>10.2%}"
        )

    # Save final models fitted on the full
    # training split only.
    joblib.dump(
        logistic,
        MODEL_DIR / "logistic_router.joblib"
    )

    joblib.dump(
        ridge,
        MODEL_DIR / "ridge_router.joblib"
    )

    # Save OOF scores for reproducible analysis.
    oof = pd.DataFrame({
        "image_id": data["image_id"],
        "group_id": data["group_id"],
        "signed_gain": y_gain,
        "positive_gain": y_binary,
        "confidence_score": scores["confidence"],
        "logistic_score": scores["logistic"],
        "ridge_score": scores["ridge"],
    })

    oof.to_csv(
        METRIC_DIR / "train_router_oof.csv",
        index=False
    )

    logistic_summary = {
        key: value
        for key, value in logistic_result.items()
        if key != "scores"
    }

    ridge_summary = {
        key: value
        for key, value in ridge_result.items()
        if key != "scores"
    }

    summary = {
        "seed": SEED,
        "features": feature_columns,
        "small_recall": float(small_recall),
        "large_recall": float(large_recall),
        "positive_prevalence": float(
            y_binary.mean()
        ),
        "logistic": logistic_summary,
        "ridge": ridge_summary,
        "routing_results": routing_results,
    }

    with open(
        METRIC_DIR / "router_training_summary.json",
        "w"
    ) as f:
        json.dump(summary, f, indent=2)

    print("\n=== SELECTED HYPERPARAMETERS ===")
    print(json.dumps(logistic_summary, indent=2))
    print(json.dumps(ridge_summary, indent=2))

    print("\n=== TOP RIDGE COEFFICIENTS ===")

    coefficients = ridge.named_steps["model"].coef_

    important = sorted(
        zip(feature_columns, coefficients),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    for name, coefficient in important[:10]:
        print(f"{name:35s} {coefficient:+.6f}")

    print(f"\nModels saved to: {MODEL_DIR}")
    print("Router training complete.")


if __name__ == "__main__":
    main()
