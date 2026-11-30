
import json
from pathlib import Path
from collections import Counter, defaultdict

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/raw/CODA/base-val-1500"
IMAGE_DIR = DATA_DIR / "images"
ANNOTATION_FILE = DATA_DIR / "corner_case.json"

OUTPUT_DIR = ROOT / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

# CODA category ID -> zero-indexed YOLO COCO class ID.
# Conservative mapping: direct semantic equivalents only.
CODA_TO_COCO = {
    1: 0,    # pedestrian -> person
    3: 2,    # car -> car
    4: 7,    # truck -> truck
    7: 5,    # bus -> bus
    8: 1,    # bicycle -> bicycle
    10: 3,   # motorcycle -> motorcycle
    17: 16,  # dog -> dog
    25: 9,   # traffic_light -> traffic light
    28: 28,  # suitcace -> suitcase
    32: 56,  # chair -> chair
}


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def xywh_to_xyxy(bbox):
    x, y, w, h = bbox

    return [
        float(x),
        float(y),
        float(x + w),
        float(y + h),
    ]


def get_group_id(filename):
    # Provisional grouping based on filename prefix.
    # Keep potentially correlated frames together.
    return Path(filename).stem.split("_")[0]


def prepare_dataset():
    data = load_json(ANNOTATION_FILE)

    categories = {
        cat["id"]: cat["name"]
        for cat in data["categories"]
    }

    annotations_by_image = defaultdict(list)

    for ann in data["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    records = []
    missing = []
    invalid_boxes = 0
    crowd_boxes = 0

    for img in data["images"]:
        filename = img["file_name"]
        image_path = IMAGE_DIR / filename

        if not image_path.is_file():
            missing.append(filename)
            continue

        objects = []

        for ann in annotations_by_image[img["id"]]:

            if ann.get("iscrowd", 0):
                crowd_boxes += 1
                continue

            category_id = ann["category_id"]

            x, y, w, h = ann["bbox"]

            if w <= 0 or h <= 0:
                invalid_boxes += 1
                continue

            objects.append({
                "annotation_id": ann["id"],
                "category_id": category_id,
                "category_name": categories[category_id],
                "coco_class_id": CODA_TO_COCO.get(category_id),
                "bbox_xyxy": xywh_to_xyxy(ann["bbox"]),
                "area": float(ann.get("area", w * h)),
            })

        records.append({
            "image_id": img["id"],
            "file_name": filename,
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "width": img["width"],
            "height": img["height"],
            "period": img.get("period", "unknown"),
            "weather": img.get("weather", "unknown"),
            "group_id": get_group_id(filename),
            "objects": objects,
        })

    records.sort(key=lambda r: r["image_id"])

    print("\n=== DATASET FILTERING ===")
    print(f"Original images: {len(data['images'])}")
    print(f"Available images: {len(records)}")
    print(f"Missing images: {len(missing)}")
    print(f"Invalid boxes excluded: {invalid_boxes}")
    print(f"Crowd boxes excluded: {crowd_boxes}")

    external_files = set(
        load_json(DATA_DIR / "kitti_indices.json")
    ) | set(
        load_json(DATA_DIR / "nuscenes_indices.json")
    )

    print(
        "Missing files exactly match external indices:",
        set(missing) == external_files
    )

    return records, missing


def create_splits(records):
    groups = [r["group_id"] for r in records]

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.40,
        random_state=SEED,
    )

    train_idx, remaining_idx = next(
        first_split.split(records, groups=groups)
    )

    train = [records[i] for i in train_idx]
    remaining = [records[i] for i in remaining_idx]

    remaining_groups = [
        r["group_id"] for r in remaining
    ]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=SEED,
    )

    val_idx, test_idx = next(
        second_split.split(
            remaining,
            groups=remaining_groups
        )
    )

    val = [remaining[i] for i in val_idx]
    test = [remaining[i] for i in test_idx]

    splits = {
        "train": train,
        "val": val,
        "test": test,
    }

    group_sets = {
        name: {r["group_id"] for r in subset}
        for name, subset in splits.items()
    }

    assert group_sets["train"].isdisjoint(group_sets["val"])
    assert group_sets["train"].isdisjoint(group_sets["test"])
    assert group_sets["val"].isdisjoint(group_sets["test"])

    assert sum(map(len, splits.values())) == len(records)

    return splits


def summarize(records):
    objects = [
        obj
        for record in records
        for obj in record["objects"]
    ]

    compatible = [
        obj for obj in objects
        if obj["coco_class_id"] is not None
    ]

    return {
        "images": len(records),
        "groups": len({r["group_id"] for r in records}),
        "objects": len(objects),
        "coco_compatible_objects": len(compatible),
        "coco_compatible_fraction": (
            len(compatible) / max(len(objects), 1)
        ),
        "images_with_compatible_objects": sum(
            any(
                obj["coco_class_id"] is not None
                for obj in r["objects"]
            )
            for r in records
        ),
        "categories": dict(Counter(
            obj["category_name"] for obj in objects
        )),
        "weather": dict(Counter(
            r["weather"] for r in records
        )),
        "period": dict(Counter(
            r["period"] for r in records
        )),
    }


def main():
    records, missing = prepare_dataset()
    splits = create_splits(records)

    statistics = {
        "seed": SEED,
        "full_dataset": summarize(records),
        "splits": {},
    }

    print("\n=== DATASET STATISTICS ===")
    print(json.dumps(statistics["full_dataset"], indent=2))

    print("\n=== DATASET SPLITS ===")

    for name, subset in splits.items():
        stats = summarize(subset)
        statistics["splits"][name] = stats

        save_json(
            subset,
            OUTPUT_DIR / f"{name}.json"
        )

        print(f"\n{name.upper()}")
        print(f"Images: {stats['images']}")
        print(f"Groups: {stats['groups']}")
        print(f"Objects: {stats['objects']}")
        print(
            "COCO-compatible objects:",
            stats["coco_compatible_objects"]
        )
        print(
            "Compatible object coverage:",
            f"{stats['coco_compatible_fraction']:.2%}"
        )
        print(
            "Images with compatible objects:",
            stats["images_with_compatible_objects"]
        )

    save_json(records, OUTPUT_DIR / "dataset.json")
    save_json(missing, OUTPUT_DIR / "missing_images.json")
    save_json(statistics, OUTPUT_DIR / "dataset_stats.json")

    print("\nGroup overlap check: PASSED")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Dataset preparation complete.")


if __name__ == "__main__":
    main()
