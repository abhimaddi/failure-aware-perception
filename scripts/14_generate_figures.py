
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "outputs/metrics"
V2 = ROOT / "outputs/v2"
BENCHMARKS = ROOT / "outputs/benchmarks"
FIGURES = ROOT / "outputs/figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "small": "#64748b",
    "large": "#2563eb",
    "v1": "#d97706",
    "v2": "#15803d",
    "confidence": "#9333ea",
    "random": "#94a3b8",
    "oracle": "#b91c1c",
}


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save(fig, name):

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        path = FIGURES / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            dpi=300
        )

        print(f"Saved: {path.name}")

    plt.close(fig)


def format_axes(ax):

    ax.grid(
        True,
        alpha=0.2,
        linestyle="--"
    )

    ax.set_axisbelow(True)


def plot_routing(report, split):

    if split == "validation":
        rows = report["routing_comparison"]
    else:
        rows = report["routing_results"]

    budgets = [
        row["budget"] * 100
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    methods = {
        "random": "Random",
        "confidence": "Confidence",
        "v1": "Handcrafted (V1)",
        "v2": "Latent (V2)",
        "oracle": "Oracle",
    }

    for method, label in methods.items():

        if method == "random" and split == "validation":

            recalls = [
                row["random_recall"] * 100
                for row in rows
            ]

        else:

            recalls = [
                row[method]["recall"] * 100
                for row in rows
            ]

        ax.plot(
            budgets,
            recalls,
            marker="o",
            markersize=4,
            linewidth=2 if method == "v2" else 1.5,
            color=COLORS[method],
            linestyle="--" if method == "oracle" else "-",
            label=label
        )

    ax.axhline(
        report["large_recall"] * 100,
        color=COLORS["large"],
        linestyle=":",
        label="YOLO11l only"
    )

    ax.axhline(
        report["small_recall"] * 100,
        color=COLORS["small"],
        linestyle=":",
        label="YOLO11n only"
    )

    ax.set_xlabel("Heavyweight fallback budget (%)")
    ax.set_ylabel("Class-agnostic localization recall (%)")

    ax.legend(
        loc="best",
        ncol=2,
        frameon=False
    )

    format_axes(ax)

    save(fig, f"01_routing_{split}")


def plot_ablation(report):

    experiments = sorted(
        report["experiments"],
        key=lambda row: row["validation"]["auroc"]
    )

    names = [
        row["name"].replace("_", " ")
        for row in experiments
    ]

    auc = [
        row["validation"]["auroc"]
        for row in experiments
    ]

    ap = [
        row["validation"]["average_precision"]
        for row in experiments
    ]

    selected = report[
        "selected_experiment"
    ]["name"]

    colors = [
        COLORS["v2"]
        if row["name"] == selected
        else COLORS["small"]
        for row in experiments
    ]

    fig, ax = plt.subplots(figsize=(7, 5))

    y = np.arange(len(names))

    ax.barh(
        y - 0.18,
        auc,
        height=0.35,
        color=colors,
        label="AUROC"
    )

    ax.barh(
        y + 0.18,
        ap,
        height=0.35,
        color=colors,
        alpha=0.45,
        label="Average precision"
    )

    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)

    ax.axvline(
        0.5,
        linestyle="--",
        color="black",
        alpha=0.4
    )

    ax.set_xlabel("Validation predictive performance")
    ax.legend(frameon=False)

    format_axes(ax)

    save(fig, "02_feature_ablation")


def plot_confidence_intervals(report):

    result = next(
        row for row in report["results"]
        if np.isclose(row["budget"], 0.30)
    )

    methods = [
        "small",
        "confidence",
        "v1",
        "large"
    ]

    labels = [
        "YOLO11n",
        "Confidence",
        "Handcrafted V1",
        "YOLO11l"
    ]

    fig, ax = plt.subplots(figsize=(7, 3.5))

    for i, method in enumerate(methods):

        result_row = result[
            "paired_comparisons"
        ][method]

        estimate = (
            result_row["observed_difference"] * 100
        )

        lower = result_row["lower_95"] * 100
        upper = result_row["upper_95"] * 100

        color = (
            COLORS["v2"]
            if lower > 0
            else COLORS["small"]
        )

        # Draw interval independently of the
        # point estimate to support asymmetric CIs.
        ax.hlines(
            i, lower, upper,
            color=color,
            linewidth=2
        )

        ax.plot(
            [lower, upper],
            [i, i],
            "|",
            color=color,
            markersize=10
        )

        ax.plot(
            estimate,
            i,
            "o",
            color=color
        )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(
        np.arange(len(labels)),
        labels
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "V2 recall difference (percentage points)"
    )

    format_axes(ax)

    save(fig, "03_grouped_bootstrap")


def get_benchmark_methods(report):

    return [
        ("YOLO11n", report["small_only"]),
        ("V2 (10%)", report["adaptive"][0]),
        ("V2 (30%)", report["adaptive"][1]),
        ("YOLO11l", report["large_only"]),
    ]


def plot_latency(report):

    methods = get_benchmark_methods(report)

    labels = [
        name for name, _ in methods
    ]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for i, (metric, label, color) in enumerate([
        ("mean_ms", "Mean", "#2563eb"),
        ("median_ms", "Median", "#15803d"),
        ("p95_ms", "P95", "#d97706"),
    ]):

        values = [
            row[metric]
            for _, row in methods
        ]

        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=label,
            color=color
        )

    ax.set_xticks(x, labels)
    ax.set_ylabel("Latency (ms)")
    ax.legend(frameon=False)

    format_axes(ax)

    save(fig, "04_end_to_end_latency")


def plot_latency_recall(report, test):

    methods = get_benchmark_methods(report)

    recalls = [
        test["small_recall"],
        report["adaptive"][0]["cached_outcome_recall"],
        report["adaptive"][1]["cached_outcome_recall"],
        test["large_recall"],
    ]

    colors = [
        COLORS["small"],
        "#0d9488",
        COLORS["v2"],
        COLORS["large"],
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for (name, row), recall, color in zip(
        methods, recalls, colors
    ):

        latency = row["mean_ms"]

        ax.scatter(
            latency,
            recall * 100,
            color=color,
            s=65,
            zorder=3
        )

        ax.annotate(
            name,
            (latency, recall * 100),
            xytext=(5, 8),
            textcoords="offset points"
        )

    ax.set_xlabel("Measured mean latency (ms)")

    ax.set_ylabel(
        "Cached localization recall (%)"
    )

    ax.set_xlim(5, 48)

    format_axes(ax)

    save(fig, "05_latency_recall_tradeoff")


def plot_threshold_generalization(report):

    target = [
        row["target_budget"] * 100
        for row in report["adaptive"]
    ]

    actual = [
        row["escalation_fraction"] * 100
        for row in report["adaptive"]
    ]

    x = np.arange(len(target))

    fig, ax = plt.subplots(figsize=(5.5, 4))

    bars1 = ax.bar(
        x - 0.18,
        target,
        width=0.36,
        label="Target escalation",
        color=COLORS["small"]
    )

    bars2 = ax.bar(
        x + 0.18,
        actual,
        width=0.36,
        label="Observed escalation",
        color=COLORS["v2"]
    )

    ax.bar_label(
        bars1,
        fmt="%.1f%%",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_xticks(
        x,
        ["10% threshold", "30% threshold"]
    )

    ax.set_ylabel("Escalated images (%)")
    ax.set_ylim(0, 38)
    ax.legend(frameon=False)

    format_axes(ax)

    save(fig, "06_threshold_generalization")


def plot_detector_complementarity():

    splits = ["train", "val", "test"]

    reports = [
        load_json(
            METRICS /
            f"{split}_class_agnostic_summary.json"
        )
        for split in splits
    ]

    categories = [
        ("both_detect", "Both detect", "#15803d"),
        ("recovered_objects", "Large only", "#2563eb"),
        ("lost_objects", "Small only", "#d97706"),
        ("both_miss", "Both miss", "#cbd5e1"),
    ]

    fig, ax = plt.subplots(figsize=(7, 4))

    bottom = np.zeros(len(splits))

    for key, label, color in categories:

        values = np.array([
            row[key] /
            row["ground_truth_objects"] * 100
            for row in reports
        ])

        ax.bar(
            splits,
            values,
            bottom=bottom,
            color=color,
            label=label
        )

        bottom += values

    ax.set_ylabel("Annotated objects (%)")
    ax.set_ylim(0, 100)

    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01)
    )

    format_axes(ax)

    save(fig, "07_detector_complementarity")


def main():

    print("=" * 65)
    print("GENERATING RESEARCH FIGURES")
    print("=" * 65)

    ablation = load_json(
        V2 / "ablation_results.json"
    )

    test = load_json(
        V2 / "test_results.json"
    )

    statistics = load_json(
        V2 / "statistical_analysis.json"
    )

    latency = load_json(
        BENCHMARKS / "latency_results_mps.json"
    )

    plot_routing(ablation, "validation")
    plot_routing(test, "test")
    plot_ablation(ablation)
    plot_confidence_intervals(statistics)
    plot_latency(latency)
    plot_latency_recall(latency, test)
    plot_threshold_generalization(latency)
    plot_detector_complementarity()

    print(f"\nFigures saved to: {FIGURES}")
    print("Figure generation complete.")


if __name__ == "__main__":
    main()
