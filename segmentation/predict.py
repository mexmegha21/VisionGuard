import os
import sys
import cv2
import numpy as np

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

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "segmentation_predictions"
)

IMG_SIZE = 128

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Check Model
# ============================================================

if not os.path.exists(MODEL_PATH):

    print("ERROR: Trained model not found.")
    print("\nExpected location:")
    print(MODEL_PATH)

    raise SystemExit


# ============================================================
# Get Input Image
# ============================================================

if len(sys.argv) > 1:

    # Image supplied from command line
    image_path = sys.argv[1]

    # Convert relative path to absolute path
    if not os.path.isabs(image_path):
        image_path = os.path.join(
            BASE_DIR,
            image_path
        )

else:

    # Default image
    image_path = os.path.join(
        BASE_DIR,
        "datasets",
        "segmentation",
        "images",
        "0001TP_006690.png"
    )


# ============================================================
# Check Input Image
# ============================================================

if not os.path.exists(image_path):

    print("\nERROR: Input image not found.")
    print("Image path:")
    print(image_path)

    raise SystemExit


# ============================================================
# Load Model
# ============================================================

print("=" * 60)
print("VisionGuard - Segmentation Prediction")
print("=" * 60)

print("\nLoading trained model...")

model = build_unet()

model.load_weights(
    MODEL_PATH
)

print("Model loaded successfully.")

print("\nInput image:")
print(image_path)


# ============================================================
# Read Image
# ============================================================

original = cv2.imread(
    image_path
)

if original is None:

    print("\nERROR: Could not read image.")

    raise SystemExit


original_height = original.shape[0]
original_width = original.shape[1]


# ============================================================
# Prepare Image
# ============================================================

rgb = cv2.cvtColor(
    original,
    cv2.COLOR_BGR2RGB
)

resized = cv2.resize(
    rgb,
    (IMG_SIZE, IMG_SIZE),
    interpolation=cv2.INTER_AREA
)

normalized = (
    resized.astype(np.float32)
    / 255.0
)

input_image = np.expand_dims(
    normalized,
    axis=0
)


# ============================================================
# Generate Prediction
# ============================================================

print("\nGenerating prediction...")

prediction = model.predict(
    input_image,
    verbose=0
)

prediction = prediction[0, :, :, 0]


# ============================================================
# Probability Statistics
# ============================================================

print("\nPrediction statistics:")
print("Minimum probability :", float(prediction.min()))
print("Maximum probability :", float(prediction.max()))
print("Mean probability    :", float(prediction.mean()))


# ============================================================
# Convert Prediction To Binary Mask
# ============================================================

if len(sys.argv) > 2:
    THRESHOLD = float(sys.argv[2])
else:
    THRESHOLD = 0.45
print(f"\nUsing threshold: {THRESHOLD}")

binary_mask = (
    prediction > THRESHOLD
).astype(np.uint8)
binary_mask = binary_mask * 255


# ============================================================
# Resize Mask To Original Image
# ============================================================

binary_mask = cv2.resize(
    binary_mask,
    (original_width, original_height),
    interpolation=cv2.INTER_NEAREST
)


# ============================================================
# Calculate Road Coverage
# ============================================================

road_pixels = np.sum(
    binary_mask > 0
)

total_pixels = (
    original_height *
    original_width
)

road_percentage = (
    road_pixels /
    total_pixels
) * 100


print(
    f"\nRoad Coverage : {road_percentage:.2f}%"
)


# ============================================================
# Create Overlay
# ============================================================

overlay = original.copy()

road_region = np.zeros_like(
    original
)

# Green channel
road_region[:, :, 1] = binary_mask

overlay = cv2.addWeighted(
    original,
    0.7,
    road_region,
    0.3,
    0
)


# ============================================================
# Save Results
# ============================================================

base_name = os.path.splitext(
    os.path.basename(image_path)
)[0]


original_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_original.jpg"
)

mask_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_mask.png"
)

overlay_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_overlay.jpg"
)


cv2.imwrite(
    original_output,
    original
)

cv2.imwrite(
    mask_output,
    binary_mask
)

cv2.imwrite(
    overlay_output,
    overlay
)


# ============================================================
# Save Statistics
# ============================================================

stats_file = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_results.txt"
)

with open(
    stats_file,
    "w",
    encoding="utf-8"
) as f:

    f.write("VisionGuard Segmentation Prediction\n")
    f.write("=" * 50 + "\n\n")

    f.write(
        f"Input Image : {image_path}\n"
    )

    f.write(
        f"Road Coverage : {road_percentage:.2f}%\n"
    )

    f.write(
        f"Minimum Probability : "
        f"{float(prediction.min()):.6f}\n"
    )

    f.write(
        f"Maximum Probability : "
        f"{float(prediction.max()):.6f}\n"
    )

    f.write(
        f"Mean Probability : "
        f"{float(prediction.mean()):.6f}\n"
    )

    f.write(
        f"Threshold : {THRESHOLD}\n"
    )


# ============================================================
# Completed
# ============================================================

print("\n" + "=" * 60)
print("Prediction Completed")
print("=" * 60)

print("\nOriginal:")
print(original_output)

print("\nBinary Mask:")
print(mask_output)

print("\nOverlay:")
print(overlay_output)

print("\nResults:")
print(stats_file)

print("\nRoad Coverage:")
print(f"{road_percentage:.2f}%")

print("=" * 60)