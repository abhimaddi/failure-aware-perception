
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
WEIGHT_DIR = ROOT / "weights"
OUTPUT_DIR = ROOT / "outputs/embeddings"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAYERS = [16, 19, 22]


def get_device():

    if torch.cuda.is_available():
        return "cuda:0"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def load_dataset(split):

    with open(
        DATA_DIR / f"{split}.json", "r"
    ) as f:
        return json.load(f)


class EmbeddingExtractor:

    def __init__(self, model, layer_indices):

        self.model = model
        self.layer_indices = layer_indices

        self.activations = {}
        self.tensor_shapes = {}
        self.handles = []

        network = model.model.model

        for index in layer_indices:

            handle = network[index].register_forward_hook(
                self.make_hook(index)
            )

            self.handles.append(handle)

    def make_hook(self, layer_index):

        def hook(module, inputs, output):

            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    f"Layer {layer_index} output "
                    f"is not a tensor."
                )

            if output.ndim != 4:
                raise ValueError(
                    f"Unexpected tensor shape: "
                    f"{output.shape}"
                )

            self.tensor_shapes[layer_index] = (
                tuple(output.shape)
            )

            # Global average pooling:
            # B x C x H x W -> B x C
            pooled = output.detach().float().mean(
                dim=(2, 3)
            )

            self.activations[layer_index] = pooled

        return hook

    def clear(self):

        self.activations.clear()

    def get_embeddings(self):

        missing = set(
            self.layer_indices
        ) - set(self.activations)

        if missing:
            raise RuntimeError(
                f"Missing layer activations: {missing}"
            )

        embeddings = [
            self.activations[index]
            for index in self.layer_indices
        ]

        combined = torch.cat(
            embeddings, dim=1
        )

        return combined.cpu().numpy()

    def remove_hooks(self):

        for handle in self.handles:
            handle.remove()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train"
    )

    parser.add_argument(
        "--device",
        default=get_device()
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    records = load_dataset(args.split)

    if args.limit is not None:

        assert args.limit > 0

        records = records[:args.limit]

    assert args.batch_size > 0
    assert records

    print("=" * 70)
    print("MULTISCALE LATENT FEATURE EXTRACTION")
    print("=" * 70)

    print(f"Split: {args.split}")
    print(f"Images: {len(records)}")
    print(f"Device: {args.device}")
    print(f"Layers: {LAYERS}")
    print(f"Batch size: {args.batch_size}")

    model = YOLO(
        str(WEIGHT_DIR / "yolo11n.pt")
    )

    predict_kwargs = {
        "device": args.device,
        "imgsz": 640,
        "conf": 0.01,
        "iou": 0.7,
        "max_det": 300,
        "rect": False,
        "verbose": False,
    }

    # Initialize the predictor and backend before
    # attaching hooks to the active network.
    first_image = str(
        ROOT / records[0]["image_path"]
    )

    # Register hooks before initializing the predictor.
    extractor = EmbeddingExtractor(
        model, LAYERS
    )

    # Initialize and warm up the inference backend.
    model.predict(
        source=first_image,
        **predict_kwargs
    )

    extractor.clear()

    all_embeddings = []
    image_ids = []
    group_ids = []

    printed_shapes = False

    try:

        for start in tqdm(
            range(
                0,
                len(records),
                args.batch_size
            ),
            desc=f"Extracting {args.split}"
        ):

            batch = records[
                start:start + args.batch_size
            ]

            paths = [
                str(ROOT / row["image_path"])
                for row in batch
            ]

            extractor.clear()

            with torch.inference_mode():

                results = model.predict(
                    source=paths,
                    batch=len(batch),
                    **predict_kwargs
                )

            embeddings = (
                extractor.get_embeddings()
            )

            assert len(embeddings) == len(batch)
            assert len(results) == len(batch)

            for record, result in zip(
                batch, results
            ):

                assert Path(result.path).name == (
                    record["file_name"]
                )

            assert np.isfinite(embeddings).all()

            if not printed_shapes:

                print("\n=== ACTIVATION SHAPES ===")

                for index in LAYERS:

                    shape = (
                        extractor.tensor_shapes[index]
                    )

                    print(
                        f"Layer {index}: {shape}"
                    )

                print(
                    f"Combined embedding: "
                    f"{embeddings.shape}"
                )

                printed_shapes = True

            all_embeddings.append(embeddings)

            image_ids.extend([
                row["image_id"]
                for row in batch
            ])

            group_ids.extend([
                row["group_id"]
                for row in batch
            ])

    finally:

        extractor.remove_hooks()

    matrix = np.concatenate(
        all_embeddings, axis=0
    )

    assert len(matrix) == len(records)
    assert len(set(image_ids)) == len(image_ids)

    feature_names = [
        f"latent_{i:03d}"
        for i in range(matrix.shape[1])
    ]

    dataframe = pd.DataFrame(
        matrix,
        columns=feature_names
    )

    dataframe.insert(
        0, "group_id", group_ids
    )

    dataframe.insert(
        0, "image_id", image_ids
    )

    # Keep smoke-test files separate from full caches.
    suffix = (
        f"_limit{args.limit}"
        if args.limit is not None
        else ""
    )

    output_path = (
        OUTPUT_DIR
        / f"{args.split}_embeddings{suffix}.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False
    )

    summary = {
        "split": args.split,
        "images": len(matrix),
        "embedding_dimension": matrix.shape[1],
        "layers": LAYERS,
        "pooling": "global_average",
        "device": args.device,
        "mean": float(matrix.mean()),
        "std": float(matrix.std()),
        "min": float(matrix.min()),
        "max": float(matrix.max()),
        "feature_columns": feature_names,
    }

    summary_path = (
        OUTPUT_DIR
        / f"{args.split}_summary{suffix}.json"
    )

    with open(summary_path, "w") as f:

        json.dump(summary, f, indent=2)

    print("\n=== EMBEDDING STATISTICS ===")

    for key, value in summary.items():

        if key != "feature_columns":
            print(f"{key}: {value}")

    print(f"\nSaved: {output_path}")
    print("Embedding extraction complete.")


if __name__ == "__main__":
    main()
