
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
WEIGHTS_DIR = ROOT / "weights"
OUTPUT_DIR = ROOT / "outputs/predictions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["yolo11n", "yolo11l"]
SPLITS = ["train", "val", "test"]


def get_device():
    if torch.cuda.is_available():
        return "cuda:0"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()

    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def load_split(split):
    with open(DATA_DIR / f"{split}.json", "r") as f:
        return json.load(f)


def serialize_predictions(result):
    predictions = []

    if result.boxes is None:
        return predictions

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    for bbox, score, class_id in zip(
        boxes, scores, classes
    ):
        class_id = int(class_id)

        predictions.append({
            "bbox_xyxy": bbox.tolist(),
            "score": float(score),
            "class_id": class_id,
            "class_name": result.names[class_id],
        })

    return predictions


def run_inference(model_name, model, split, records, args):

    output_path = (
        OUTPUT_DIR / f"{split}_{model_name}.jsonl"
    )

    temp_path = output_path.with_suffix(".tmp")

    wall_times = []
    detection_counts = []

    print(f"\nModel: {model_name}")
    print(f"Split: {split}")
    print(f"Images: {len(records)}")

    # Warm up the detector before collecting timings.
    first_image = str(
        ROOT / records[0]["image_path"]
    )

    predict_kwargs = {
        "device": args.device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.nms_iou,
        "max_det": args.max_det,
        "rect": False,
        "verbose": False,
    }

    for _ in range(5):
        model.predict(
            source=first_image,
            **predict_kwargs
        )

    synchronize(args.device)

    with open(temp_path, "w") as f:

        for start in tqdm(
            range(0, len(records), args.batch_size),
            desc=f"{model_name} | {split}"
        ):

            batch = records[
                start:start + args.batch_size
            ]

            paths = [
                str(ROOT / record["image_path"])
                for record in batch
            ]

            synchronize(args.device)
            start_time = perf_counter()

            results = model.predict(
                source=paths,
                batch=len(batch),
                **predict_kwargs
            )

            synchronize(args.device)

            elapsed_ms = (
                perf_counter() - start_time
            ) * 1000

            ms_per_image = elapsed_ms / len(batch)

            assert len(results) == len(batch)

            for record, result in zip(batch, results):

                assert Path(result.path).name == (
                    record["file_name"]
                )

                predictions = serialize_predictions(result)

                actual_height, actual_width = (
                    result.orig_shape
                )

                assert (
                    actual_width == record["width"]
                    and actual_height == record["height"]
                ), f"Image dimensions differ: {result.path}"

                output = {
                    "image_id": record["image_id"],
                    "file_name": record["file_name"],
                    "model": model_name,
                    "split": split,
                    "image_width": actual_width,
                    "image_height": actual_height,
                    "batch_wall_ms_per_image": ms_per_image,
                    "speed_ms": {
                        key: float(value)
                        for key, value in result.speed.items()
                        if value is not None
                    },
                    "predictions": predictions,
                }

                f.write(json.dumps(output) + "\n")

                wall_times.append(ms_per_image)
                detection_counts.append(len(predictions))

    # Validate the cache before marking it complete.
    with open(temp_path, "r") as f:
        cached_ids = [
            json.loads(line)["image_id"]
            for line in f
        ]

    expected_ids = [
        record["image_id"] for record in records
    ]

    assert len(cached_ids) == len(expected_ids)
    assert len(set(cached_ids)) == len(cached_ids)
    assert set(cached_ids) == set(expected_ids)

    temp_path.replace(output_path)

    summary = {
        "model": model_name,
        "split": split,
        "images": len(records),
        "device": args.device,
        "mean_batch_wall_ms_per_image": float(
            np.mean(wall_times)
        ),
        "median_batch_wall_ms_per_image": float(
            np.median(wall_times)
        ),
        "mean_detections_per_image": float(
            np.mean(detection_counts)
        ),
        "total_detections": int(
            sum(detection_counts)
        ),
    }

    print("\nInference summary:")
    print(json.dumps(summary, indent=2))

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default=get_device()
    )

    parser.add_argument(
        "--batch-size", type=int, default=8
    )

    parser.add_argument(
        "--imgsz", type=int, default=640
    )

    parser.add_argument(
        "--conf", type=float, default=0.01
    )

    parser.add_argument(
        "--nms-iou", type=float, default=0.7
    )

    parser.add_argument(
        "--max-det", type=int, default=300
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=["train"]
    )

    parser.add_argument(
        "--limit", type=int, default=None
    )

    args = parser.parse_args()

    if args.limit is not None:
        assert args.limit > 0

    print("=" * 60)
    print("FAILURE-AWARE PERCEPTION: BASELINE INFERENCE")
    print("=" * 60)

    print(f"Device: {args.device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {args.imgsz}")
    print(f"Cache confidence: {args.conf}")
    print(f"NMS IoU: {args.nms_iou}")

    summaries = []

    for model_name in MODELS:

        checkpoint = WEIGHTS_DIR / f"{model_name}.pt"

        print(f"\nLoading {checkpoint.name}")

        model = YOLO(str(checkpoint))

        for split in args.splits:

            records = load_split(split)

            if args.limit is not None:
                records = records[:args.limit]

            summary = run_inference(
                model_name,
                model,
                split,
                records,
                args
            )

            summaries.append(summary)

        del model

        if args.device == "mps":
            torch.mps.empty_cache()

        elif args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    report = {
        "config": vars(args),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "results": summaries,
    }

    with open(
        OUTPUT_DIR / "inference_summary.json", "w"
    ) as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("BASELINE INFERENCE COMPLETE")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
