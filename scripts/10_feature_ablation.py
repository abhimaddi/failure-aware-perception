
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    mean_squared_error,
)

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "outputs/features"
EMBED_DIR = ROOT / "outputs/embeddings"
METRIC_DIR = ROOT / "outputs/metrics"
MODEL_DIR = ROOT / "outputs/models"

OUTPUT_DIR = ROOT / "outputs/v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

ALPHAS = [
    1.0, 10.0, 50.0,
    100.0, 500.0, 1000.0
]

PCA_COMPONENTS = [8, 16, 32]

BUDGETS = [
    0.05, 0.10, 0.20,
    0.30, 0.40, 0.50
]

PRIMARY_BUDGET = 0.10


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_split(split):

    handcrafted = pd.read_csv(
        FEATURE_DIR / f"{split}_features.csv"
    )

    embeddings = pd.read_csv(
        EMBED_DIR / f"{split}_embeddings.csv"
    )

    assert handcrafted["image_id"].is_unique
    assert embeddings["image_id"].is_unique

    assert set(handcrafted["image_id"]) == set(
        embeddings["image_id"]
    )

    data = handcrafted.merge(
        embeddings,
        on="image_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_embedding")
    )

    assert len(data) == len(handcrafted)

    # Confirm both feature sources refer to
    # the same image groups.
    assert (
        data["group_id"].astype(str)
        == data["group_id_embedding"].astype(str)
    ).all()

    data = data.drop(
        columns=["group_id_embedding"]
    )

    return data


def get_feature_groups():

    summary = load_json(
        METRIC_DIR / "router_training_summary.json"
    )

    handcrafted = summary["features"]

    confidence = [
        col for col in handcrafted
        if (
            col.startswith("confidence_")
            or col.startswith("count_conf_")
            or col == "total_candidates"
            or col == "low_confidence_fraction"
            or col == "very_low_confidence_fraction"
        )
    ]

    geometry = [
        col for col in handcrafted
        if (
            col.startswith("area_")
            or col.startswith("aspect_ratio_")
            or col.startswith("center_x_")
            or col.startswith("center_y_")
            or col == "small_box_fraction"
            or col == "tiny_box_fraction"
        )
    ]

    semantic = [
        col for col in handcrafted
        if (
            col.startswith("class_count_")
            or col == "unique_classes"
            or col == "class_entropy"
            or col == "dominant_class_fraction"
        )
    ]

    assert set(
        confidence + geometry + semantic
    ) == set(handcrafted)

    return {
        "confidence": confidence,
        "geometry": geometry,
        "semantic": semantic,
        "handcrafted": handcrafted,
    }


def create_experiments(feature_groups, latent):

    experiments = []

    for name, columns in feature_groups.items():

        experiments.append({
            "name": name,
            "handcrafted": columns,
            "latent": [],
            "pca": None,
        })

    for components in PCA_COMPONENTS:

        experiments.append({
            "name": f"latent_pca{components}",
            "handcrafted": [],
            "latent": latent,
            "pca": components,
        })

        experiments.append({
            "name": f"combined_pca{components}",
            "handcrafted": feature_groups[
                "handcrafted"
            ],
            "latent": latent,
            "pca": components,
        })

    return experiments


def create_model(experiment, alpha):

    transformers = []

    if experiment["handcrafted"]:

        transformers.append((
            "handcrafted",
            StandardScaler(),
            experiment["handcrafted"],
        ))

    if experiment["latent"]:

        latent_pipeline = Pipeline([
            ("scale_before_pca", StandardScaler()),

            (
                "pca",
                PCA(
                    n_components=experiment["pca"],
                    random_state=SEED,
                ),
            ),

            ("scale_after_pca", StandardScaler()),
        ])

        transformers.append((
            "latent",
            latent_pipeline,
            experiment["latent"],
        ))

    preprocessing = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    # Every preprocessing operation is fitted
    # within each training fold.
    return Pipeline([
        ("features", preprocessing),
        ("router", Ridge(alpha=alpha)),
    ])


def select_top_k(scores, budget):

    k = int(
        np.floor(len(scores) * budget)
    )

    return np.argsort(
        -np.asarray(scores),
        kind="stable"
    )[:k]


def evaluate_routing(data, scores, budget):

    selected = select_top_k(scores, budget)

    gains = data["signed_gain"].to_numpy()

    gt = int(
        data["ground_truth"].sum()
    )

    small_tp = int(
        data["small_tp"].sum()
    )

    selected_gain = int(
        gains[selected].sum()
    )

    return {
        "budget": budget,
        "selected_images": len(selected),

        "net_gain": selected_gain,

        "matched_objects": (
            small_tp + selected_gain
        ),

        "recall": (
            small_tp + selected_gain
        ) / gt,

        "positive_escalations": int(
            (gains[selected] > 0).sum()
        ),

        "negative_escalations": int(
            (gains[selected] < 0).sum()
        ),
    }


def evaluate_scores(data, scores):

    y_binary = data[
        "positive_gain"
    ].to_numpy()

    y_gain = data[
        "signed_gain"
    ].to_numpy()

    routing = [
        evaluate_routing(
            data, scores, budget
        )
        for budget in BUDGETS
    ]

    return {
        "average_precision": float(
            average_precision_score(
                y_binary, scores
            )
        ),

        "auroc": float(
            roc_auc_score(
                y_binary, scores
            )
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_gain, scores
                )
            )
        ),

        "mean_net_gain": float(
            np.mean([
                row["net_gain"]
                for row in routing
            ])
        ),

        "primary_budget": evaluate_routing(
            data,
            scores,
            PRIMARY_BUDGET
        ),

        "routing": routing,
    }


def tune_experiment(
    experiment,
    train,
    val,
    splits
):

    y_train = train["signed_gain"].to_numpy()

    best = None
    trials = []

    for alpha in ALPHAS:

        model = create_model(
            experiment, alpha
        )

        oof_scores = cross_val_predict(
            model,
            train,
            y_train,
            cv=splits,
            method="predict",
        )

        metrics = evaluate_scores(
            train, oof_scores
        )

        result = {
            "alpha": alpha,
            **metrics,
        }

        trials.append(result)

        # Select regularization strength
        # using training-fold results only.
        if (
            best is None
            or result["mean_net_gain"]
            > best["mean_net_gain"]
        ):
            best = result

    model = create_model(
        experiment,
        best["alpha"]
    )

    model.fit(
        train,
        y_train
    )

    val_scores = model.predict(val)

    val_metrics = evaluate_scores(
        val, val_scores
    )

    return model, {
        "name": experiment["name"],

        "input_dimensions": (
            len(experiment["handcrafted"])
            + (experiment["pca"] or 0)
        ),

        "selected_alpha": best["alpha"],

        "cross_validation": best,

        "validation": val_metrics,

        "all_trials": trials,
    }, val_scores


def evaluate_random(data, budget):

    rng = np.random.default_rng(SEED)

    recalls = []

    for _ in range(1000):

        scores = rng.random(len(data))

        result = evaluate_routing(
            data, scores, budget
        )

        recalls.append(
            result["recall"]
        )

    return float(np.mean(recalls))


def main():

    print("=" * 75)
    print("VERSION 2: FEATURE ABLATION")
    print("=" * 75)

    train = load_split("train")
    val = load_split("val")

    assert set(
        train["group_id"]
    ).isdisjoint(
        set(val["group_id"])
    )

    feature_groups = get_feature_groups()

    latent = [
        col for col in train.columns
        if col.startswith("latent_")
    ]

    assert len(latent) == 448

    input_columns = (
        feature_groups["handcrafted"]
        + latent
    )

    assert np.isfinite(
        train[input_columns].to_numpy()
    ).all()

    assert np.isfinite(
        val[input_columns].to_numpy()
    ).all()

    print(f"Training images: {len(train)}")
    print(f"Validation images: {len(val)}")

    print("\n=== FEATURE GROUPS ===")

    for name, columns in feature_groups.items():
        print(f"{name}: {len(columns)}")

    print(f"Latent: {len(latent)}")

    y_binary = train[
        "positive_gain"
    ].to_numpy()

    groups = train[
        "group_id"
    ].to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(
        cv.split(
            train,
            y_binary,
            groups
        )
    )

    experiments = create_experiments(
        feature_groups,
        latent
    )

    print(
        f"\nExperiments: {len(experiments)}"
    )

    print(
        f"Hyperparameter configurations: "
        f"{len(experiments) * len(ALPHAS)}"
    )

    results = []

    models = {}

    score_table = val[[
        "image_id",
        "group_id",
        "ground_truth",
        "small_tp",
        "large_tp",
        "signed_gain",
        "positive_gain",
    ]].copy()

    print("\n=== ABLATION RESULTS ===")

    print(
        f"{'Experiment':<22}"
        f"{'Dims':>6}"
        f"{'Alpha':>9}"
        f"{'CV Gain':>10}"
        f"{'Val AUC':>10}"
        f"{'Val AP':>10}"
        f"{'R@10%':>10}"
    )

    for experiment in experiments:

        model, result, scores = (
            tune_experiment(
                experiment,
                train,
                val,
                splits
            )
        )

        name = result["name"]

        models[name] = model

        results.append(result)

        score_table[name] = scores

        metrics = result["validation"]

        print(
            f"{name:<22}"
            f"{result['input_dimensions']:>6}"
            f"{result['selected_alpha']:>9.1f}"
            f"{result['cross_validation']['mean_net_gain']:>10.2f}"
            f"{metrics['auroc']:>10.4f}"
            f"{metrics['average_precision']:>10.4f}"
            f"{metrics['primary_budget']['recall']:>10.2%}"
        )

    # Select the proposed V2 representation
    # using validation mean signed gain.
    enhanced_results = [
        row for row in results
        if (
            row["name"].startswith("latent_")
            or row["name"].startswith("combined_")
        )
    ]

    best = max(
        enhanced_results,
        key=lambda row: (
            row["validation"]["mean_net_gain"]
        )
    )

    best_name = best["name"]

    best_model = models[best_name]

    best_scores = score_table[
        best_name
    ].to_numpy()

    # Original frozen V1 model.
    v1_model = joblib.load(
        MODEL_DIR / "ridge_router.joblib"
    )

    v1_scores = v1_model.predict(
        val[
            feature_groups["handcrafted"]
        ].to_numpy(dtype=float)
    )

    confidence_scores = (
        1.0
        - val["confidence_max"].to_numpy()
    )

    oracle_scores = val[
        "signed_gain"
    ].to_numpy(dtype=float)

    score_table["v1_original"] = v1_scores

    score_table[
        "confidence_baseline"
    ] = confidence_scores

    gt = val["ground_truth"].sum()

    small_recall = (
        val["small_tp"].sum() / gt
    )

    large_recall = (
        val["large_tp"].sum() / gt
    )

    print("\n=== SELECTED V2 ROUTER ===")

    print(f"Representation: {best_name}")

    print(
        f"Alpha: {best['selected_alpha']}"
    )

    print(
        f"Dimensions: {best['input_dimensions']}"
    )

    print("\n=== VALIDATION BASELINES ===")

    print(
        f"Small only: {small_recall:.4%}"
    )

    print(
        f"Large only: {large_recall:.4%}"
    )

    print("\n=== V1 VS V2 ROUTING ===")

    print(
        f"{'Budget':>8}"
        f"{'Random':>11}"
        f"{'Confidence':>13}"
        f"{'V1 Ridge':>11}"
        f"{'V2 Ridge':>11}"
        f"{'Oracle':>11}"
    )

    comparisons = []

    for budget in BUDGETS:

        row = {
            "budget": budget,

            "random_recall": evaluate_random(
                val, budget
            ),

            "confidence": evaluate_routing(
                val,
                confidence_scores,
                budget
            ),

            "v1": evaluate_routing(
                val,
                v1_scores,
                budget
            ),

            "v2": evaluate_routing(
                val,
                best_scores,
                budget
            ),

            "oracle": evaluate_routing(
                val,
                oracle_scores,
                budget
            ),
        }

        comparisons.append(row)

        print(
            f"{budget:>8.0%}"
            f"{row['random_recall']:>11.2%}"
            f"{row['confidence']['recall']:>13.2%}"
            f"{row['v1']['recall']:>11.2%}"
            f"{row['v2']['recall']:>11.2%}"
            f"{row['oracle']['recall']:>11.2%}"
        )

    print("\n=== V1 PREDICTIVE METRICS ===")

    v1_metrics = evaluate_scores(
        val, v1_scores
    )

    print(
        f"AUROC: {v1_metrics['auroc']:.4f}"
    )

    print(
        f"AP: {v1_metrics['average_precision']:.4f}"
    )

    print("\n=== V2 PREDICTIVE METRICS ===")

    v2_metrics = evaluate_scores(
        val, best_scores
    )

    print(
        f"AUROC: {v2_metrics['auroc']:.4f}"
    )

    print(
        f"AP: {v2_metrics['average_precision']:.4f}"
    )

    joblib.dump(
        best_model,
        OUTPUT_DIR / "enhanced_router.joblib"
    )

    score_table.to_csv(
        OUTPUT_DIR / "val_ablation_scores.csv",
        index=False
    )

    report = {
        "seed": SEED,
        "selection_split": "validation",
        "primary_budget": PRIMARY_BUDGET,
        "experiments": results,
        "selected_experiment": best,
        "v1_metrics": v1_metrics,
        "v2_metrics": v2_metrics,
        "small_recall": float(small_recall),
        "large_recall": float(large_recall),
        "routing_comparison": comparisons,
    }

    with open(
        OUTPUT_DIR / "ablation_results.json",
        "w"
    ) as f:
        json.dump(report, f, indent=2)

    print(
        f"\nResults saved to: {OUTPUT_DIR}"
    )

    print("Feature ablation complete.")


if __name__ == "__main__":
    main()
