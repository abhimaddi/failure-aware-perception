
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

V2_DIR = ROOT / "outputs/v2"

SEED = 42
REPETITIONS = 5000

BUDGETS = [0.10, 0.20, 0.30, 0.40, 0.50]


def select_top_k(scores, budget):

    k = int(np.floor(len(scores) * budget))

    return np.argsort(
        -np.asarray(scores),
        kind="stable"
    )[:k]


def calculate_recall(data, score_column, budget):

    gt = data["ground_truth"].sum()

    if gt == 0:
        return np.nan

    small_tp = data["small_tp"].sum()

    if score_column == "small_only":
        return small_tp / gt

    if score_column == "large_only":
        return data["large_tp"].sum() / gt

    selected = select_top_k(
        data[score_column].to_numpy(),
        budget
    )

    gain = (
        data["signed_gain"]
        .to_numpy()[selected]
        .sum()
    )

    return (small_tp + gain) / gt


def confidence_interval(values):

    values = np.asarray(values)

    return {
        "mean": float(np.mean(values)),
        "lower_95": float(
            np.percentile(values, 2.5)
        ),
        "upper_95": float(
            np.percentile(values, 97.5)
        ),
    }


def main():

    data = pd.read_csv(
        V2_DIR / "test_router_scores.csv"
    )

    assert data["image_id"].is_unique

    methods = {
        "small": "small_only",
        "large": "large_only",
        "confidence": "confidence_score",
        "v1": "v1_score",
        "v2": "v2_score",
        "oracle": "oracle_score",
    }

    groups = [
        group.index.to_numpy()
        for _, group in data.groupby("group_id")
    ]

    rng = np.random.default_rng(SEED)

    print("=" * 75)
    print("GROUPED BOOTSTRAP STATISTICAL ANALYSIS")
    print("=" * 75)

    print(f"Images: {len(data)}")
    print(f"Groups: {len(groups)}")
    print(f"Bootstrap repetitions: {REPETITIONS}")

    # Use identical group resamples for every
    # method to preserve paired comparisons.
    bootstrap_indices = []

    for _ in range(REPETITIONS):

        sampled_groups = rng.integers(
            0,
            len(groups),
            size=len(groups)
        )

        indices = np.concatenate([
            groups[i]
            for i in sampled_groups
        ])

        bootstrap_indices.append(indices)

    results = []

    for budget in BUDGETS:

        estimates = {
            name: calculate_recall(
                data, column, budget
            )
            for name, column in methods.items()
        }

        distributions = {
            name: []
            for name in methods
        }

        print(f"\n=== BUDGET {budget:.0%} ===")

        for indices in bootstrap_indices:

            sample = data.iloc[indices]

            if sample["ground_truth"].sum() == 0:
                continue

            for name, column in methods.items():

                recall = calculate_recall(
                    sample,
                    column,
                    budget
                )

                distributions[name].append(recall)

        intervals = {}

        for name, values in distributions.items():

            intervals[name] = confidence_interval(
                values
            )

            ci = intervals[name]

            print(
                f"{name:12s} "
                f"Recall={estimates[name]:.2%} "
                f"95% CI=["
                f"{ci['lower_95']:.2%}, "
                f"{ci['upper_95']:.2%}]"
            )

        comparisons = {}

        print("\nPaired recall differences:")

        for baseline in [
            "confidence", "v1", "large", "small"
        ]:

            differences = (
                np.array(distributions["v2"])
                - np.array(distributions[baseline])
            )

            interval = confidence_interval(
                differences
            )

            observed = (
                estimates["v2"]
                - estimates[baseline]
            )

            excludes_zero = (
                interval["lower_95"] > 0
                or interval["upper_95"] < 0
            )

            comparisons[baseline] = {
                "observed_difference": float(
                    observed
                ),
                **interval,
                "interval_excludes_zero": bool(
                    excludes_zero
                ),
                "bootstrap_positive_fraction": float(
                    (differences > 0).mean()
                ),
            }

            print(
                f"V2 vs {baseline:12s} "
                f"Delta={observed * 100:+.3f} pp "
                f"95% CI=["
                f"{interval['lower_95'] * 100:+.3f}, "
                f"{interval['upper_95'] * 100:+.3f}] pp"
            )

        results.append({
            "budget": budget,
            "point_estimates": estimates,
            "confidence_intervals": intervals,
            "paired_comparisons": comparisons,
        })

    report = {
        "method": "paired_group_bootstrap",
        "evaluation_type": "exploratory",
        "grouping": "filename_prefix",
        "groups": len(groups),
        "images": len(data),
        "repetitions": REPETITIONS,
        "seed": SEED,
        "results": results,
    }

    output_path = (
        V2_DIR / "statistical_analysis.json"
    )

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved: {output_path}")
    print("Statistical analysis complete.")


if __name__ == "__main__":
    main()
