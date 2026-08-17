import os
import numpy as np
import tensorflow as tf

from model import build_unet


# ============================================================
# Paths
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_segmentation_model.keras"
)


# ============================================================
# Load Model
# ============================================================

print("=" * 60)
print("VisionGuard - Model Weight Check")
print("=" * 60)

print("\nModel path:")
print(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Model file not found.")
    raise SystemExit

print("\nBuilding U-Net...")

model = build_unet()

print("Loading saved weights...")

model.load_weights(MODEL_PATH)

print("Weights loaded successfully.")


# ============================================================
# Check Weights
# ============================================================

weights = model.get_weights()

print("\nNumber of weight arrays:")
print(len(weights))

print("\nChecking weight statistics...")
print("=" * 60)

for i, weight in enumerate(weights):

    print(
        f"Weight {i:02d} | "
        f"Shape: {weight.shape} | "
        f"Mean: {np.mean(weight):.8f} | "
        f"Std: {np.std(weight):.8f} | "
        f"Min: {np.min(weight):.8f} | "
        f"Max: {np.max(weight):.8f}"
    )


# ============================================================
# Test Random Inputs
# ============================================================

print("\n" + "=" * 60)
print("Testing Model With Different Inputs")
print("=" * 60)

image1 = np.random.rand(
    1, 128, 128, 3
).astype(np.float32)

image2 = np.random.rand(
    1, 128, 128, 3
).astype(np.float32)

prediction1 = model.predict(
    image1,
    verbose=0
)

prediction2 = model.predict(
    image2,
    verbose=0
)


# ============================================================
# Prediction Statistics
# ============================================================

print("\nPrediction 1:")
print(
    "Min:",
    float(prediction1.min())
)

print(
    "Max:",
    float(prediction1.max())
)

print(
    "Mean:",
    float(prediction1.mean())
)


print("\nPrediction 2:")
print(
    "Min:",
    float(prediction2.min())
)

print(
    "Max:",
    float(prediction2.max())
)

print(
    "Mean:",
    float(prediction2.mean())
)


# ============================================================
# Compare Predictions
# ============================================================

difference = np.mean(
    np.abs(
        prediction1 - prediction2
    )
)

print("\n" + "=" * 60)

print(
    "Difference between predictions:",
    float(difference)
)

if difference < 1e-8:

    print("\nWARNING:")
    print(
        "The model is producing almost identical "
        "predictions for different inputs."
    )

else:

    print("\nGOOD:")
    print(
        "The model responds differently to different inputs."
    )

print("=" * 60)