
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

model = YOLO(
    str(ROOT / "weights/yolo11n.pt")
)

network = model.model

print("=" * 80)
print("YOLO11n ARCHITECTURE INSPECTION")
print("=" * 80)

print(f"\nTask: {model.task}")

print(
    f"Total parameters: "
    f"{sum(p.numel() for p in network.parameters()):,}"
)

print("\n=== NETWORK LAYERS ===\n")

for index, layer in enumerate(network.model):

    layer_type = layer.__class__.__name__

    parameters = sum(
        p.numel() for p in layer.parameters()
    )

    source = getattr(layer, "f", None)

    print(
        f"Layer {index:02d} | "
        f"{layer_type:25s} | "
        f"Params: {parameters:>10,} | "
        f"From: {source}"
    )

print("\n=== MODEL CONFIGURATION ===")

print(network.yaml)

print("\nArchitecture inspection complete.")
