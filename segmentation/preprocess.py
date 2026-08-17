
import os
import cv2
import numpy as np

# =====================================================
# Paths
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MASK_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "segmentation",
    "masks"
)

BINARY_MASK_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "segmentation",
    "binary_masks"
)

os.makedirs(BINARY_MASK_DIR, exist_ok=True)

# =====================================================
# Road color
# =====================================================

# RGB value representing ROAD in your dataset
ROAD_COLOR = np.array([128, 64, 128])

# =====================================================
# Process masks
# =====================================================

print("=" * 60)
print("VisionGuard - Binary Road Mask Generation")
print("=" * 60)

mask_files = sorted([
    f for f in os.listdir(MASK_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

print("Masks found:", len(mask_files))
print()

processed = 0

for mask_name in mask_files:

    mask_path = os.path.join(MASK_DIR, mask_name)

    # Read mask
    mask = cv2.imread(mask_path)

    if mask is None:
        print("Could not read:", mask_name)
        continue

    # OpenCV reads BGR, convert to RGB
    mask_rgb = cv2.cvtColor(
        mask,
        cv2.COLOR_BGR2RGB
    )

    # -------------------------------------------------
    # Extract road only
    # -------------------------------------------------

    road_mask = np.all(
        mask_rgb == ROAD_COLOR,
        axis=2
    )

    # Convert:
    # Road       -> 255
    # Everything -> 0

    binary_mask = np.zeros(
        road_mask.shape,
        dtype=np.uint8
    )

    binary_mask[road_mask] = 255

    # -------------------------------------------------
    # Save
    # -------------------------------------------------

    output_path = os.path.join(
        BINARY_MASK_DIR,
        mask_name
    )

    cv2.imwrite(
        output_path,
        binary_mask
    )

    processed += 1

print()
print("=" * 60)
print("Processing Completed")
print("=" * 60)
print("Processed masks:", processed)
print("Output folder:")
print(BINARY_MASK_DIR)