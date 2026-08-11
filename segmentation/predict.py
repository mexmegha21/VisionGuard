import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

# ============================================
# Paths
# ============================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_segmentation_model.keras"
)

import sys

if len(sys.argv) > 1:
    IMAGE_PATH = sys.argv[1]
else:
    IMAGE_PATH = os.path.join(
        BASE_DIR,
        "datasets",
        "segmentation",
        "images",
        "0001TP_006690.png"
    )


OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "static",
    "results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_MASK = os.path.join(
    OUTPUT_DIR,
    "predicted_mask.png"
)

IMG_SIZE = 128

# ============================================
# Load Model
# ============================================

print("Loading Segmentation Model...")

model = load_model(MODEL_PATH)

print("Model Loaded Successfully!")

# ============================================
# Read Image
# ============================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(f"Image not found:\n{IMAGE_PATH}")

original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

image = cv2.resize(original, (IMG_SIZE, IMG_SIZE))
image = image.astype(np.float32) / 255.0

image = np.expand_dims(image, axis=0)

# ============================================
# Predict Mask
# ============================================

print("Predicting...")

prediction = model.predict(image, verbose=0)

mask = prediction[0]

# Convert probability mask to binary mask
mask = (mask > 0.5).astype(np.uint8)

mask = mask[:, :, 0] * 255

# Resize mask back to original image size
mask = cv2.resize(
    mask,
    (original.shape[1], original.shape[0])
)

# Save mask
cv2.imwrite(OUTPUT_MASK, mask)

# ============================================
# Overlay Mask
# ============================================

colored_mask = cv2.applyColorMap(mask, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(
    cv2.cvtColor(original, cv2.COLOR_RGB2BGR),
    0.7,
    colored_mask,
    0.3,
    0
)

OVERLAY_PATH = os.path.join(
    OUTPUT_DIR,
    "overlay.png"
)

cv2.imwrite(OVERLAY_PATH, overlay)

# ============================================
# Display Results
# ============================================

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(original)
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(mask, cmap="gray")
plt.title("Predicted Mask")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title("Overlay")
plt.axis("off")

plt.tight_layout()
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.savefig(
    os.path.join(OUTPUT_DIR, "segmentation_result.png"),
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Segmentation result saved successfully!")

print("\n====================================")
print("Prediction Completed Successfully!")
print("====================================")
print("Mask Saved    :", OUTPUT_MASK)
print("Overlay Saved :", OVERLAY_PATH)