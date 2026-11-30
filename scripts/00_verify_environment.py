from pathlib import Path
from time import perf_counter

import torch
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

if torch.cuda.is_available():
    DEVICE = "cuda:0"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"Using device: {DEVICE}")

WEIGHTS = ROOT / "weights"
WEIGHTS.mkdir(exist_ok=True)


def synchronize():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE.startswith("cuda"):
        torch.cuda.synchronize()


def benchmark(checkpoint):
    print(f"\nLoading {checkpoint}...")

    model = YOLO(str(WEIGHTS / checkpoint))

    image = np.zeros((640, 640, 3), dtype=np.uint8)

    kwargs = {
        "source": image,
        "device": DEVICE,
        "imgsz": 640,
        "half": False,
        "verbose": False,
    }

    # Warmup
    for _ in range(5):
        model.predict(**kwargs)

    timings = []

    # Benchmark
    for _ in range(20):
        synchronize()
        start = perf_counter()

        model.predict(**kwargs)

        synchronize()
        timings.append((perf_counter() - start) * 1000)

    params = sum(p.numel() for p in model.model.parameters())

    print(f"Parameters: {params:,}")
    print(f"Mean latency: {np.mean(timings):.2f} ms")
    print(f"Median latency: {np.median(timings):.2f} ms")
    print(f"P95 latency: {np.percentile(timings, 95):.2f} ms")


if __name__ == "__main__":
    benchmark("yolo11n.pt")
    benchmark("yolo11l.pt")

    print("\nVerification complete.")