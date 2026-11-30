# Repository preparation verification

Verified November 30, 2026 using the original local Python 3.11 `failure-aware` environment.

- Parsed all 15 experiment scripts successfully.
- Ran the README's seven cached reproduction commands in a separate temporary copy, including both V1 evaluation splits, the V2 ablation and evaluation, 5,000-resample grouped bootstrap and figure generation. All completed successfully.
- Compared regenerated V1 validation and test routing JSON, V2 test-results JSON and bootstrap JSON with the original saved artifacts. All structures and numeric values matched (numeric tolerance: relative 1e-9, absolute 1e-12).
- Kept the original saved numeric artifacts and figures in this repository.
- Checked ignore rules against raw data, processed annotations, checkpoints, serialized routers, credentials and backup experiment paths.
- Reviewed publication files for private absolute paths, credential markers and machine inventory; removed the original Conda environment prefix.

This verifies reproduction from the numeric caches. It does not constitute a fresh environment installation, new detector inference, new hardware latency measurements or independent held-out testing. Raw data and checkpoint setup remain required for detector and latency reproduction.
