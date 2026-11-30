# Dataset setup

Acquire the original CODA `base-val-1500` release using the [official dataset site](https://coda-dataset.github.io/) and [documentation](https://coda-dataset.github.io/documentation.html). Follow its data-access and license conditions. This repository does not redistribute images or annotations.

Expected layout from the repository root:

```text
data/raw/CODA/base-val-1500/
  images/                  # 1,057 available ONCE-derived images
  corner_case.json
  kitti_indices.json
  nuscenes_indices.json
```

`02_prepare_dataset.py` expects exactly the names above. Some upstream releases refer to nuScenes sample tokens with a different filename; inspect the actual file and its JSON structure before adapting it. The code expects the index JSON files to provide the filenames of the missing external images. Retain the original annotations and exclude the unavailable KITTI/nuScenes images, matching the recorded experiment. A different image subset changes the split and results.

Run `01_inspect_dataset.py` and `02_prepare_dataset.py` from the project root. The latter writes relative image paths and processed annotation records to `data/processed/`, splits by filename prefix at seed 42, and checks that groups do not cross splits. The recorded train/validation/test sizes are 622/223/212, with 4,413 objects in total.

All source and processed data in this directory, except this README, are ignored by Git. The repository includes derived feature and embedding tables for router reproduction without raw data. See the root README for commands.
