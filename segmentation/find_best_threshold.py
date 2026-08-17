import os
import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from model import build_unet


# ============================================================
# Paths
# ============================================================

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

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_segmentation_model.keras"
)

IMG_SIZE = 128
TEST_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# Dice
# ============================================================

def dice_score(y_true, y_pred):

    smooth = 1e-7

    intersection = np.sum(
        y_true * y_pred
    )

    return (
        (2.0 * intersection + smooth)
        /
        (
            np.sum(y_true)
            +
            np.sum(y_pred)
            +
            smooth
        )
    )


# ============================================================
# IoU
# ============================================================

def iou_score(y_true, y_pred):

    smooth = 1e-7

    intersection = np.sum(
        y_true * y_pred
    )

    union = (
        np.sum(y_true)
        +
        np.sum(y_pred)
        -
        intersection
    )

    return (
        (intersection + smooth)
        /
        (union + smooth)
    )


# ============================================================
# Start
# ============================================================

print("=" * 60)
print("VisionGuard - Best Segmentation Threshold")
print("=" * 60)

print("\nLoading dataset...")


# ============================================================
# Get Files
# ============================================================

image_files = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith(
        (".png", ".jpg", ".jpeg")
    )
])

mask_files = sorted([
    f for f in os.listdir(MASK_DIR)
    if f.lower().endswith(
        (".png", ".jpg", ".jpeg")
    )
])


print(
    "Images found :",
    len(image_files)
)

print(
    "Masks found  :",
    len(mask_files)
)


# ============================================================
# IMPORTANT
# Pair images and masks by sorted order
# ============================================================

if len(image_files) != len(mask_files):

    print("\nERROR:")
    print(
        "Number of images and masks are different."
    )

    raise SystemExit


if len(image_files) == 0:

    print("\nERROR: Dataset is empty.")

    raise SystemExit


print(
    "Matched pairs:",
    len(image_files)
)


# ============================================================
# Create Image-Mask Pairs
# ============================================================

pairs = list(
    zip(
        image_files,
        mask_files
    )
)


# ============================================================
# SAME 80/10/10 SPLIT USED DURING TRAINING
# ============================================================

print("\nCreating test dataset...")

train_pairs, temp_pairs = train_test_split(
    pairs,
    test_size=0.20,
    random_state=RANDOM_STATE
)

val_pairs, test_pairs = train_test_split(
    temp_pairs,
    test_size=0.50,
    random_state=RANDOM_STATE
)

print(
    "Total pairs:",
    len(pairs)
)

print(
    "Training pairs:",
    len(train_pairs)
)

print(
    "Validation pairs:",
    len(val_pairs)
)

print(
    "Test pairs:",
    len(test_pairs)
)




# ============================================================
# Load Test Data
# ============================================================

print("\nLoading test images and masks...")

test_images = []
test_masks = []


for image_name, mask_name in test_pairs:

    image_path = os.path.join(
        IMAGE_DIR,
        image_name
    )

    mask_path = os.path.join(
        MASK_DIR,
        mask_name
    )

    image = cv2.imread(
        image_path
    )

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        continue

    if mask is None:
        continue


    # --------------------------------------------------------
    # Image
    # --------------------------------------------------------

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    image = (
        image.astype(np.float32)
        / 255.0
    )


    # --------------------------------------------------------
    # Mask
    # --------------------------------------------------------

    mask = cv2.resize(
        mask,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    mask = (
        mask > 127
    ).astype(np.float32)


    test_images.append(
        image
    )

    test_masks.append(
        mask
    )


test_images = np.array(
    test_images,
    dtype=np.float32
)

test_masks = np.array(
    test_masks,
    dtype=np.float32
)


print(
    "\nTest Images:",
    test_images.shape
)

print(
    "Test Masks :",
    test_masks.shape
)


# ============================================================
# Load Model
# ============================================================

print("\nLoading trained model...")

if not os.path.exists(MODEL_PATH):

    print(
        "\nERROR: Model not found:"
    )

    print(
        MODEL_PATH
    )

    raise SystemExit


model = build_unet()

model.load_weights(
    MODEL_PATH
)

print(
    "Model loaded successfully."
)


# ============================================================
# Generate Predictions
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    test_images,
    batch_size=8,
    verbose=1
)

predictions = predictions[
    :, :, :, 0
]


print("\nPrediction statistics:")

print(
    "Minimum probability:",
    np.min(predictions)
)

print(
    "Maximum probability:",
    np.max(predictions)
)

print(
    "Mean probability   :",
    np.mean(predictions)
)


# ============================================================
# Thresholds
# ============================================================

thresholds = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]


print("\n")
print("=" * 60)
print("THRESHOLD EVALUATION")
print("=" * 60)

print(
    f"{'Threshold':<12}"
    f"{'Dice':<15}"
    f"{'IoU':<15}"
    f"{'Coverage':<15}"
)

print("-" * 60)


results = []


# ============================================================
# Evaluate
# ============================================================

for threshold in thresholds:

    dice_values = []
    iou_values = []
    coverage_values = []


    for i in range(
        len(test_masks)
    ):

        true_mask = test_masks[i]

        predicted_mask = (
            predictions[i] >= threshold
        ).astype(np.float32)


        dice = dice_score(
            true_mask,
            predicted_mask
        )

        iou = iou_score(
            true_mask,
            predicted_mask
        )

        coverage = (
            np.mean(predicted_mask)
            * 100
        )


        dice_values.append(
            dice
        )

        iou_values.append(
            iou
        )

        coverage_values.append(
            coverage
        )


    mean_dice = np.mean(
        dice_values
    )

    mean_iou = np.mean(
        iou_values
    )

    mean_coverage = np.mean(
        coverage_values
    )


    results.append(
        (
            threshold,
            mean_dice,
            mean_iou,
            mean_coverage
        )
    )


    print(
        f"{threshold:<12.2f}"
        f"{mean_dice:<15.4f}"
        f"{mean_iou:<15.4f}"
        f"{mean_coverage:<15.2f}%"
    )


# ============================================================
# Best Threshold
# ============================================================

best = max(
    results,
    key=lambda x: x[1]
)

best_threshold = best[0]
best_dice = best[1]
best_iou = best[2]
best_coverage = best[3]


print("\n")
print("=" * 60)
print("BEST THRESHOLD")
print("=" * 60)

print(
    f"Best Threshold : {best_threshold:.2f}"
)

print(
    f"Best Dice      : {best_dice:.4f}"
)

print(
    f"Best IoU       : {best_iou:.4f}"
)

print(
    f"Road Coverage  : {best_coverage:.2f}%"
)


# ============================================================
# Save Results
# ============================================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "segmentation_evaluation"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


RESULT_FILE = os.path.join(
    OUTPUT_DIR,
    "best_threshold.txt"
)


with open(
    RESULT_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "VisionGuard - Best Segmentation Threshold\n"
    )

    f.write("=" * 60 + "\n\n")

    f.write(
        f"Test Images : {len(test_images)}\n\n"
    )

    f.write(
        "Threshold\tDice\tIoU\tCoverage\n"
    )

    for threshold, dice, iou, coverage in results:

        f.write(
            f"{threshold:.2f}\t"
            f"{dice:.4f}\t"
            f"{iou:.4f}\t"
            f"{coverage:.2f}%\n"
        )

    f.write("\n")

    f.write(
        f"Best Threshold : {best_threshold:.2f}\n"
    )

    f.write(
        f"Best Dice      : {best_dice:.4f}\n"
    )

    f.write(
        f"Best IoU       : {best_iou:.4f}\n"
    )

    f.write(
        f"Road Coverage  : {best_coverage:.2f}%\n"
    )


print("\nResults saved to:")
print(RESULT_FILE)

print(
    "\nThreshold analysis completed successfully."
)

print("=" * 60)