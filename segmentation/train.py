
import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping
)

from model import build_unet


# ==================================================
# Paths
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "segmentation",
    "images"
)

MASK_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "segmentation",
    "binary_masks"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "visionguard_segmentation_model.keras"
)

IMG_SIZE = 128


# ==================================================
# Create Model Directory
# ==================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ==================================================
# Read Dataset
# ==================================================

images = []
masks = []

print("VisionGuard - Segmentation Model Training")
print("=" * 50)

print("\nLoading Dataset...")


image_files = sorted(
    os.listdir(IMAGE_DIR)
)

matched_count = 0
skipped_count = 0


for img_name in image_files:

    # --------------------------------------------------
    # Only process image files
    # --------------------------------------------------

    if not img_name.lower().endswith(
        (".png", ".jpg", ".jpeg")
    ):
        continue

    img_path = os.path.join(
        IMAGE_DIR,
        img_name
    )

    # --------------------------------------------------
    # Find Corresponding Binary Mask
    # --------------------------------------------------

    base_name = os.path.splitext(
        img_name
    )[0]

    possible_masks = [
        base_name + ".png",
        base_name + "_L.png",
        base_name + ".jpg",
        base_name + "_L.jpg"
    ]

    mask_path = None

    for mask_name in possible_masks:

        candidate = os.path.join(
            MASK_DIR,
            mask_name
        )

        if os.path.exists(candidate):

            mask_path = candidate
            break

    # --------------------------------------------------
    # Skip If Mask Not Found
    # --------------------------------------------------

    if mask_path is None:

        skipped_count += 1
        continue

    # --------------------------------------------------
    # Read Image
    # --------------------------------------------------

    image = cv2.imread(
        img_path
    )

    if image is None:

        skipped_count += 1
        continue

    # Convert BGR → RGB

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Resize Image

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------
    # Read Mask
    # --------------------------------------------------

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:

        skipped_count += 1
        continue

    # IMPORTANT:
    # Use nearest-neighbor interpolation for masks

    mask = cv2.resize(
        mask,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    # --------------------------------------------------
    # Normalize Image
    # --------------------------------------------------

    image = image.astype(
        np.float32
    ) / 255.0

    # --------------------------------------------------
    # Normalize Mask
    # --------------------------------------------------

    mask = mask.astype(
        np.float32
    ) / 255.0

    # --------------------------------------------------
    # Ensure Binary Mask
    # --------------------------------------------------

    mask = (
        mask > 0.5
    ).astype(
        np.float32
    )

    # Add channel dimension

    mask = np.expand_dims(
        mask,
        axis=-1
    )

    # --------------------------------------------------
    # Add To Dataset
    # --------------------------------------------------

    images.append(
        image
    )

    masks.append(
        mask
    )

    matched_count += 1


# ==================================================
# Convert To NumPy Arrays
# ==================================================

images = np.array(
    images,
    dtype=np.float32
)

masks = np.array(
    masks,
    dtype=np.float32
)


# ==================================================
# Dataset Information
# ==================================================

print("\n" + "=" * 50)

print("Dataset Loaded")

print("=" * 50)

print(
    "Images :",
    images.shape
)

print(
    "Masks  :",
    masks.shape
)

print(
    "Matched:",
    matched_count
)

print(
    "Skipped:",
    skipped_count
)

print("=" * 50)


# ==================================================
# Check Dataset
# ==================================================

if len(images) == 0:

    print(
        "\nERROR: No images and masks were matched."
    )

    print("\nPlease check:")

    print(
        "1. datasets/segmentation/images"
    )

    print(
        "2. datasets/segmentation/binary_masks"
    )

    print(
        "3. Image and mask filenames"
    )

    raise SystemExit


# ==================================================
# Dataset Split
# ==================================================
#
# Total:
# 80% Training
# 10% Validation
# 10% Testing
#
# First split:
# 80% train
# 20% temporary
#
# Second split:
# 50% validation
# 50% test
#
# ==================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    images,
    masks,
    test_size=0.20,
    random_state=42
)


X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42
)


# ==================================================
# Print Split Information
# ==================================================

print("\nDataset Split")
print("=" * 50)

print(
    "Training Images   :",
    len(X_train)
)

print(
    "Validation Images :",
    len(X_val)
)

print(
    "Testing Images    :",
    len(X_test)
)

print("=" * 50)


# ==================================================
# Build U-Net Model
# ==================================================

print("\nBuilding U-Net Model...")

model = build_unet()

model.summary()


# ==================================================
# Model Checkpoint
# ==================================================

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)


# ==================================================
# Early Stopping
# ==================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)


# ==================================================
# Training Configuration
# ==================================================

EPOCHS = 5

BATCH_SIZE = 8


# ==================================================
# Start Training
# ==================================================

print("\nStarting Training...")
print("=" * 50)

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=[
        checkpoint,
        early_stopping
    ],

    verbose=1
)


# ==================================================
# Training Completed
# ==================================================

print("\n" + "=" * 50)

print("Training Completed")

print("=" * 50)


# ==================================================
# Load Best Model
# ==================================================

print("\nEvaluating Best Model...")

best_model = build_unet()

best_model.load_weights(
    MODEL_PATH
)


# ==================================================
# Evaluate On Test Set
# ==================================================

test_results = best_model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=1
)


# ==================================================
# Display Test Results
# ==================================================

print("\n" + "=" * 50)

print("VisionGuard Segmentation Test Results")

print("=" * 50)

for metric_name, value in zip(
    best_model.metrics_names,
    test_results
):

    print(
        f"{metric_name}: {value:.4f}"
    )

print("=" * 50)


# ==================================================
# Final Model Location
# ==================================================

print("\nBest Model Saved To:")

print(
    MODEL_PATH
)

print("\nVisionGuard Segmentation Training Finished.")

