# Failure-Aware Adaptive Inference for Resource-Efficient Autonomous Driving Perception

CS 4824 — Machine Learning, Virginia Tech · Group 15 · Fall 2026

**Authors:** Abhinav Maddi, Kashish Udhani, Sai Vinjamuri, Yash Kantheti, Satwik Valluri

## Research question

Can a learned router predict when heavyweight object detection is worth its extra computation on unusual driving scenes?

We run frozen YOLO11n and YOLO11l detectors and learn the signed localization gain, `delta = large_true_positives - small_true_positives`. A routed image uses the heavyweight detector's output; otherwise it uses the lightweight output. V1 uses 58 handcrafted prediction statistics. V2 pools activations from YOLO11n layers 16, 19 and 22 into 448 features, then applies scaling, PCA and ridge regression. The selected V2 model uses 8 PCA components and ridge alpha 100.

## Saved experimental findings

These values are from the included result files, rather than a new detector run.

| Evaluation | Result | Evidence |
|---|---:|---|
| Lightweight-only localization recall | 9.50% | `outputs/v2/test_results.json` |
| Heavyweight-only localization recall | 11.09% | same |
| Confidence routing, 30% offline budget | 10.52% | same |
| V2 routing, 30% offline budget | 11.20% | same |
| Heavyweight mean latency, Apple MPS | 38.79 ms | `outputs/benchmarks/latency_results_mps.json` |
| Adaptive mean latency, validation-calibrated 30% target | 18.41 ms | same |
| Measured speedup / latency reduction | 2.11× / 52.54% | same |
| Actual heavyweight calls under that threshold | 34 / 212 (16.04%) | same |
| Cached localization recall under that threshold | 10.29% (92.86% of heavyweight recall) | same |

**Interpretation:** V2 test evaluation is exploratory: the test set had previously been examined. Offline top-budget selection and validation-calibrated thresholds are different policies. The 30% threshold target produces a 16.04% test fallback rate because calibration drifts. Benchmark recall is computed from cached outcomes; timing is measured. The bootstrap comparison does not establish statistical superiority over confidence routing. Absolute corner-case recall remains low, and adaptive tail latency can exceed heavyweight-only latency. This project evaluates class-agnostic localization at IoU 0.5, not standard COCO mAP or deployed driving safety.

![Exploratory routing comparison](outputs/figures/01_routing_test.png)

## Repository contents

- `scripts/00_*`–`14_*`: original experiment implementation, from environment verification through figure generation.
- `outputs/features/`, `outputs/embeddings/`: derived numeric caches for rerunning router training without images or detector inference.
- `outputs/metrics/`, `outputs/v2/`: saved baseline, routing, ablation and statistical results.
- `outputs/benchmarks/`, `outputs/figures/`: saved timings and report figures.
- `requirements-lock.txt`: original recorded Python package versions.
- `environment.yml`: original Conda export with its machine-specific prefix removed.
- `data/README.md`: dataset acquisition and expected layout.

Raw images, annotations, processed annotation records, detector prediction caches, pretrained weights, serialized routers, backup experiments and machine inventory are excluded. The paper PDF and manuscript source are separate submission artifacts and are not included here.

## Environment

Use Python 3.11. The source environment used Apple MPS; CPU and CUDA are supported by the inference scripts where available.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

Alternatively, use `conda env create -f environment.yml` and `conda activate failure-aware`. The Conda file records platform-specific packages; the pip file is the preferred starting point on other platforms. The original environment exports are preserved for provenance. A fresh installation has not been verified on another machine, and platform-specific PyTorch wheels may need adjustment.

`requirements.txt` lists the direct dependencies without pins as a fallback; installing it is not an exact reproduction of the recorded environment.

## Reproduce from the included numeric caches

Run commands from the repository root. These commands fit small routing models and regenerate output files; preserve the committed results if you need to compare them. No raw images, annotations or detector weights are needed for this route.

```bash
python scripts/06_train_router.py
python scripts/07_evaluate_routing.py --split val
python scripts/07_evaluate_routing.py --split test
python scripts/10_feature_ablation.py
python scripts/11_evaluate_enhanced_router.py
python scripts/12_statistical_analysis.py
python scripts/14_generate_figures.py
```

The first step creates the V1 `.joblib` files locally; step 10 creates the V2 router. These generated model files remain ignored. The bootstrap uses 5,000 paired group resamples with seed 42. Script 14 can also regenerate figures directly from the included saved summaries.

## Reproduce detector inference from source data

Follow [data/README.md](data/README.md) first. The experiment uses the 1,057 available ONCE-derived images from CODA's `base-val-1500` release, containing 4,413 retained annotations. It uses seed-42 filename-prefix grouping with 622/223/212 train/validation/test images. Filename prefixes are a provisional sequence grouping, not a guarantee against all correlation. Do not substitute the larger CODA release without adapting and documenting the experiment.

Place the official Ultralytics YOLO11n and YOLO11l checkpoints at `weights/yolo11n.pt` and `weights/yolo11l.pt`. Script 00 loads those names through Ultralytics and may download missing checkpoints. Obtain data and weights under their respective providers' terms.

```bash
python scripts/00_verify_environment.py
python scripts/01_inspect_dataset.py
python scripts/02_prepare_dataset.py
python scripts/03_run_inference.py --device cpu --splits train val test
for split in train val test; do
  python scripts/04_evaluate_baselines.py --split "$split"
  python scripts/05_extract_features.py --split "$split"
  python scripts/09_extract_embeddings.py --split "$split" --device cpu
done
```

Then run the cached reproduction sequence above. Use `--device mps` or `--device cuda:0` for supported accelerators. Inference caches candidates at confidence 0.01, image size 640 and NMS IoU 0.7; baseline matching defaults to confidence 0.25 and IoU 0.5 with one-to-one assignment. Only ten CODA categories have conservative COCO equivalents for class-aware evaluation; the main routing target uses class-agnostic localization.

To rerun actual latency after generating the routers and providing images and checkpoints:

```bash
python scripts/13_benchmark_latency.py --device cpu --warmup 20
```

Use `--device mps` to match the recorded backend. Timings are hardware-specific and should not be assumed to reproduce on another device. Script 08 inspects the backbone and is optional. `--limit` runs in inference/embedding extraction are smoke tests, not full experimental caches.

## Attribution

Dataset: [CODA official site](https://coda-dataset.github.io/) and [documentation](https://coda-dataset.github.io/documentation.html). Detector framework and pretrained models: Ultralytics YOLO. Dataset and third-party software terms remain with their owners. This repository does not grant a new license for those materials.
