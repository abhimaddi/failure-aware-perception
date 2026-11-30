
import json
from pathlib import Path
from pprint import pprint
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/CODA/base-val-1500"
IMAGE_DIR = DATA_DIR / "images"
ANNOTATION_FILE = DATA_DIR / "corner_case.json"

with open(ANNOTATION_FILE, "r") as f:
    data = json.load(f)

image_files = [
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
]

print("\n=== DATASET OVERVIEW ===")
print(f"Images on disk: {len(image_files)}")
print(f"JSON type: {type(data).__name__}")

if isinstance(data, dict):
    print(f"Top-level keys: {list(data.keys())}")

    for key, value in data.items():
        print(f"\n=== {key.upper()} ===")
        print(f"Type: {type(value).__name__}")

        if isinstance(value, list):
            print(f"Count: {len(value)}")

            if value:
                print("First entry:")
                pprint(value[0])

        elif isinstance(value, dict):
            print(f"Keys: {list(value.keys())[:20]}")

    if "categories" in data:
        print("\n=== ALL CATEGORIES ===")
        pprint(data["categories"])

    if "annotations" in data:
        print("\n=== CATEGORY DISTRIBUTION ===")
        counts = Counter(
            ann.get("category_id")
            for ann in data["annotations"]
        )
        pprint(counts)

    if "images" in data:
        print("\n=== MISSING IMAGE FILES ===")
        missing = [
            img["file_name"]
            for img in data["images"]
            if "file_name" in img
            and not (IMAGE_DIR / img["file_name"]).exists()
        ]

        print(f"Missing images: {len(missing)}")
        print(missing[:5])

elif isinstance(data, list):
    print(f"Number of entries: {len(data)}")
    if data:
        pprint(data[0])

print("\n=== SOURCE DATASET INDICES ===")

for filename in ["nuscenes_indices.json", "kitti_indices.json"]:
    with open(DATA_DIR / filename, "r") as f:
        indices = json.load(f)

    print(f"\n{filename}")
    print(f"Type: {type(indices).__name__}")
    print(f"Count: {len(indices)}")

    if isinstance(indices, list):
        print(f"Sample: {indices[:5]}")

    elif isinstance(indices, dict):
        print(f"Sample keys: {list(indices.keys())[:5]}")

print("\nInspection complete.")
