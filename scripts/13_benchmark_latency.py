
import argparse
import importlib.util
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs/benchmarks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

V2_DIR = ROOT / "outputs/v2"

LAYERS = [16, 19, 22]
BUDGETS = [0.10, 0.30]
SEED = 42


# Reuse the original embedding extraction implementation.
spec = importlib.util.spec_from_file_location(
    "embedding_extractor",
    ROOT / "scripts/09_extract_embeddings.py"
)

embedding_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(embedding_module)

EmbeddingExtractor = embedding_module.EmbeddingExtractor


def synchronize(device):

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)

    elif device == "mps":
        torch.mps.synchronize()


def load_json(path):

    with open(path, "r") as f:
        return json.load(f)


def summarize(times):

    times = np.asarray(times, dtype=float)

    return {
        "images": len(times),
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "std_ms": float(times.std()),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "min_ms": float(times.min()),
        "max_ms": float(times.max()),
        "sequential_fps": float(1000 / times.mean()),
    }


def predict(model, image, kwargs):

    return model.predict(
        source=image,
        **kwargs
    )[0]


def output_detections(result):

    # Materialize detections on the CPU so that
    # output transfer is included in latency.
    boxes = result.boxes.data.detach().cpu().numpy()

    return boxes[boxes[:, 4] >= 0.25]


def calibrate_threshold(scores, budget):

    scores = np.sort(
        np.asarray(scores, dtype=float)
    )[::-1]

    k = int(np.floor(len(scores) * budget))

    assert 0 < k < len(scores)

    return float(
        (scores[k - 1] + scores[k]) / 2
    )


def benchmark_detector(
    model,
    frames,
    kwargs,
    device,
    description
):

    times = []

    for image in tqdm(
        frames,
        desc=description
    ):

        synchronize(device)
        start = time.perf_counter()

        result = predict(
            model,
            image,
            kwargs
        )

        output_detections(result)

        synchronize(device)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

    return summarize(times), times


def benchmark_cascade(
    small,
    large,
    router,
    extractor,
    frames,
    records,
    threshold,
    latent_columns,
    kwargs,
    device,
    budget
):

    times = []
    image_results = []

    for image, record in tqdm(
        zip(frames, records),
        total=len(frames),
        desc=f"Adaptive {budget:.0%}"
    ):

        extractor.clear()

        synchronize(device)
        start = time.perf_counter()

        # Stage 1: Lightweight inference.
        small_result = predict(
            small,
            image,
            kwargs
        )

        synchronize(device)

        inference_end = time.perf_counter()

        # Stage 2: Retrieve pooled activations.
        embedding = extractor.get_embeddings()

        assert embedding.shape == (1, 448)

        feature_frame = pd.DataFrame(
            embedding,
            columns=latent_columns
        )

        # Stage 3: Apply frozen PCA and ridge model.
        score = float(
            router.predict(feature_frame)[0]
        )

        synchronize(device)

        router_end = time.perf_counter()

        # Stage 4: Conditional heavyweight inference.
        escalate = score >= threshold

        if escalate:

            final_result = predict(
                large,
                image,
                kwargs
            )

        else:

            final_result = small_result

        output_detections(final_result)

        synchronize(device)

        end = time.perf_counter()

        elapsed = (end - start) * 1000

        times.append(elapsed)

        image_results.append({
            "image_id": record["image_id"],
            "score": score,
            "escalated": bool(escalate),
            "total_ms": elapsed,
            "small_with_hooks_ms": (
                inference_end - start
            ) * 1000,
            "router_ms": (
                router_end - inference_end
            ) * 1000,
            "final_stage_ms": (
                end - router_end
            ) * 1000,
        })

    summary = summarize(times)

    summary["target_budget"] = budget

    summary["threshold"] = threshold

    summary["escalation_fraction"] = float(
        np.mean([
            row["escalated"]
            for row in image_results
        ])
    )

    summary["heavyweight_calls"] = int(
        sum(
            row["escalated"]
            for row in image_results
        )
    )

    summary["mean_router_ms"] = float(
        np.mean([
            row["router_ms"]
            for row in image_results
        ])
    )

    return summary, image_results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="mps"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=20
    )

    args = parser.parse_args()

    assert args.warmup > 0

    if args.limit is not None:
        assert args.limit > 0

    records = load_json(
        ROOT / "data/processed/test.json"
    )

    # Fixed randomized order for all methods.
    rng = np.random.default_rng(SEED)

    order = rng.permutation(len(records))

    records = [
        records[i] for i in order
    ]

    if args.limit is not None:
        records = records[:args.limit]

    assert records

    print("=" * 75)
    print("END-TO-END ADAPTIVE INFERENCE BENCHMARK")
    print("=" * 75)

    print(f"Device: {args.device}")
    print(f"Images: {len(records)}")
    print("Batch size: 1")

    # Decode before benchmarking to exclude
    # filesystem and image decoding variability.
    frames = []

    for record in records:

        path = ROOT / record["image_path"]

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(
                f"Cannot decode image: {path}"
            )

        frames.append(image)

    small = YOLO(
        str(ROOT / "weights/yolo11n.pt")
    )

    large = YOLO(
        str(ROOT / "weights/yolo11l.pt")
    )

    # Separate lightweight model instance for
    # the adaptive pipeline with activation hooks.
    adaptive_small = YOLO(
        str(ROOT / "weights/yolo11n.pt")
    )

    router = joblib.load(
        V2_DIR / "enhanced_router.joblib"
    )

    selection = load_json(
        V2_DIR / "ablation_results.json"
    )["selected_experiment"]

    assert selection["name"] == "latent_pca8"

    latent_columns = [
        f"latent_{i:03d}"
        for i in range(448)
    ]

    validation = pd.read_csv(
        V2_DIR / "val_ablation_scores.csv"
    )

    validation_scores = validation[
        selection["name"]
    ].to_numpy()

    thresholds = {
        budget: calibrate_threshold(
            validation_scores,
            budget
        )
        for budget in BUDGETS
    }

    kwargs = {
        "device": args.device,
        "imgsz": 640,
        "conf": 0.01,
        "iou": 0.7,
        "max_det": 300,
        "rect": False,
        "half": False,
        "verbose": False,
    }

    # Register hooks before backend initialization.
    extractor = EmbeddingExtractor(
        adaptive_small,
        LAYERS
    )

    print("\n=== WARMUP ===")

    for i in range(args.warmup):

        image = frames[i % len(frames)]

        output_detections(
            predict(small, image, kwargs)
        )

        output_detections(
            predict(large, image, kwargs)
        )

        extractor.clear()

        output_detections(
            predict(
                adaptive_small,
                image,
                kwargs
            )
        )

        embedding = extractor.get_embeddings()

        router.predict(
            pd.DataFrame(
                embedding,
                columns=latent_columns
            )
        )

        synchronize(args.device)

    print("Warmup complete.")

    try:

        small_summary, small_times = (
            benchmark_detector(
                small,
                frames,
                kwargs,
                args.device,
                "Small only"
            )
        )

        large_summary, large_times = (
            benchmark_detector(
                large,
                frames,
                kwargs,
                args.device,
                "Large only"
            )
        )

        report = {
            "device": args.device,
            "batch_size": 1,
            "warmup": args.warmup,
            "images": len(records),
            "small_only": small_summary,
            "large_only": large_summary,
            "adaptive": [],
        }

        baseline_times = pd.DataFrame({
            "image_id": [
                row["image_id"]
                for row in records
            ],
            "small_ms": small_times,
            "large_ms": large_times,
        })

        suffix = args.device.replace(":", "_")

        if args.limit is not None:
            suffix += f"_limit{args.limit}"

        baseline_times.to_csv(
            OUTPUT_DIR
            / f"baseline_times_{suffix}.csv",
            index=False
        )

        print("\n=== BASELINE LATENCY ===")

        for name, summary in [
            ("Small", small_summary),
            ("Large", large_summary)
        ]:

            print(
                f"{name:12s} "
                f"Mean={summary['mean_ms']:.2f} ms | "
                f"Median={summary['median_ms']:.2f} ms | "
                f"P95={summary['p95_ms']:.2f} ms"
            )

        for budget in BUDGETS:

            summary, image_results = (
                benchmark_cascade(
                    adaptive_small,
                    large,
                    router,
                    extractor,
                    frames,
                    records,
                    thresholds[budget],
                    latent_columns,
                    kwargs,
                    args.device,
                    budget
                )
            )

            summary["speedup_vs_large"] = (
                large_summary["mean_ms"]
                / summary["mean_ms"]
            )

            summary["latency_reduction_vs_large"] = (
                1.0
                - summary["mean_ms"]
                / large_summary["mean_ms"]
            )

            # Estimate threshold-policy recall from
            # existing cached detection outcomes.
            routing = pd.DataFrame(image_results)

            cached = pd.read_csv(
                V2_DIR / "test_router_scores.csv"
            )

            merged = routing.merge(
                cached,
                on="image_id",
                validate="one_to_one"
            )

            assert len(merged) == len(records)

            matched = (
                merged["small_tp"].sum()
                + merged.loc[
                    merged["escalated"],
                    "signed_gain"
                ].sum()
            )

            summary["cached_outcome_recall"] = (
                float(matched)
                / merged["ground_truth"].sum()
            )

            summary["matched_objects_cached"] = (
                int(matched)
            )

            report["adaptive"].append(summary)

            routing.to_csv(
                OUTPUT_DIR
                / (
                    f"adaptive_{int(budget * 100)}"
                    f"_{suffix}.csv"
                ),
                index=False
            )

            print(
                f"\n=== ADAPTIVE {budget:.0%} ==="
            )

            for key, value in summary.items():
                print(f"{key}: {value}")

        output_path = (
            OUTPUT_DIR
            / f"latency_results_{suffix}.json"
        )

        with open(output_path, "w") as f:

            json.dump(
                report,
                f,
                indent=2
            )

        print(f"\nSaved: {output_path}")
        print("Latency benchmarking complete.")

    finally:

        extractor.remove_hooks()


if __name__ == "__main__":
    main()
