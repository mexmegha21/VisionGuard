import os
import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split

from model import build_unet


# ==================================================
# VisionGuard - Segmentation Evaluation
# ==================================================

print("=" * 50)
print("VisionGuard - Segmentation Evaluation")
print("=" * 50)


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

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_segmentation_model.keras"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "segmentation_evaluation"
)

IMG_SIZE = 128


# ==================================================
# Create Output Folder
# ==================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ==================================================
# Check Paths
# ==================================================

if not os.path.exists(IMAGE_DIR):

    print("\nERROR: Image directory not found:")
    print(IMAGE_DIR)
    exit()

if not os.path.exists(MASK_DIR):

    print("\nERROR: Mask directory not found:")
    print(MASK_DIR)
    exit()

if not os.path.exists(MODEL_PATH):

    print("\nERROR: Trained model not found:")
    print(MODEL_PATH)
    exit()


# ==================================================
# Load Dataset
# ==================================================

print("\nLoading Dataset...")


images = []
masks = []
image_names = []


image_files = sorted(
    os.listdir(IMAGE_DIR)
)


for img_name in image_files:

    # --------------------------------------------------
    # Only image files
    # --------------------------------------------------

    if not img_name.lower().endswith(
        (".png", ".jpg", ".jpeg")
    ):
        continue


    img_path = os.path.join(
        IMAGE_DIR,
        img_name
    )


    # ==================================================
    # Find Corresponding Mask
    # ==================================================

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
    # Skip if mask doesn't exist
    # --------------------------------------------------

    if mask_path is None:
        continue


    # ==================================================
    # Read Image
    # ==================================================

    image = cv2.imread(
        img_path
    )


    if image is None:
        continue


    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )


    # ==================================================
    # Normalize Image
    # ==================================================

    image = (
        image.astype(np.float32)
        / 255.0
    )


    # ==================================================
    # Read Mask
    # ==================================================

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )


    if mask is None:
        continue


    mask = cv2.resize(
        mask,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )


    # ==================================================
    # Normalize Mask
    # ==================================================

    mask = (
        mask.astype(np.float32)
        / 255.0
    )


    # ==================================================
    # Ensure Binary Mask
    # ==================================================

    mask = (
        mask > 0.5
    ).astype(np.float32)


    # ==================================================
    # Add Channel Dimension
    # ==================================================

    mask = np.expand_dims(
        mask,
        axis=-1
    )


    # ==================================================
    # Store
    # ==================================================

    images.append(image)

    masks.append(mask)

    image_names.append(img_name)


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

print("=" * 50)


# ==================================================
# Check Dataset
# ==================================================

if len(images) == 0:

    print("\nERROR: No images and masks were matched.")

    print("\nPlease check:")

    print("1. datasets/segmentation/images")

    print("2. datasets/segmentation/binary_masks")

    exit()


# ==================================================
# EXACT SAME TRAIN / TEST SPLIT AS train.py
# ==================================================

print("\nCreating Test Dataset...")


X_train, X_test, y_train, y_test, names_train, names_test = train_test_split(

    images,

    masks,

    image_names,

    test_size=0.20,

    random_state=42

)


# ==================================================
# Display Split
# ==================================================

print("\n" + "=" * 50)
print("Dataset Split")
print("=" * 50)

print(
    "Training Images :",
    len(X_train)
)

print(
    "Testing Images  :",
    len(X_test)
)

print("=" * 50)


# ==================================================
# Verify Expected Split
# ==================================================

if len(X_test) != 141:

    print(
        "\nWARNING: Expected 141 test images, "
        f"but found {len(X_test)}."
    )


# ==================================================
# Load Trained Model
# ==================================================

print("\nLoading trained model...")


model = build_unet()


# --------------------------------------------------
# Load only model weights
# --------------------------------------------------

model.load_weights(
    MODEL_PATH
)


print("Model loaded successfully.")


# ==================================================
# Generate Predictions
# ==================================================

print("\nGenerating predictions...")
print("=" * 50)


predictions = model.predict(

    X_test,

    batch_size=8,

    verbose=1

)


# ==================================================
# Convert Predictions To Binary Masks
# ==================================================

predictions_binary = (

    predictions > 0.5

).astype(
    np.float32
)


# ==================================================
# Calculate Segmentation Metrics
# ==================================================

smooth = 1e-6


total_intersection = 0

total_union = 0

total_true = 0

total_pred = 0


total_tp = 0

total_fp = 0

total_fn = 0

total_tn = 0


# ==================================================
# Evaluate Each Test Image
# ==================================================

for y_true, y_pred in zip(

    y_test,

    predictions_binary

):


    # --------------------------------------------------
    # Remove Channel Dimension
    # --------------------------------------------------

    true_mask = (

        y_true[:, :, 0] > 0.5

    )


    pred_mask = (

        y_pred[:, :, 0] > 0.5

    )


    # ==================================================
    # Intersection
    # ==================================================

    intersection = np.logical_and(

        true_mask,

        pred_mask

    ).sum()


    # ==================================================
    # Union
    # ==================================================

    union = np.logical_or(

        true_mask,

        pred_mask

    ).sum()


    total_intersection += intersection

    total_union += union


    # ==================================================
    # Total Positive Pixels
    # ==================================================

    total_true += true_mask.sum()

    total_pred += pred_mask.sum()


    # ==================================================
    # Confusion Matrix
    # ==================================================

    tp = np.logical_and(

        true_mask,

        pred_mask

    ).sum()


    fp = np.logical_and(

        ~true_mask,

        pred_mask

    ).sum()


    fn = np.logical_and(

        true_mask,

        ~pred_mask

    ).sum()


    tn = np.logical_and(

        ~true_mask,

        ~pred_mask

    ).sum()


    total_tp += tp

    total_fp += fp

    total_fn += fn

    total_tn += tn


# ==================================================
# Calculate Final Metrics
# ==================================================

dice = (

    2 * total_intersection + smooth

) / (

    total_true

    + total_pred

    + smooth

)


iou = (

    total_intersection + smooth

) / (

    total_union + smooth

)


precision = (

    total_tp + smooth

) / (

    total_tp

    + total_fp

    + smooth

)


recall = (

    total_tp + smooth

) / (

    total_tp

    + total_fn

    + smooth

)


accuracy = (

    total_tp + total_tn

) / (

    total_tp

    + total_tn

    + total_fp

    + total_fn

)


# ==================================================
# Display Final Results
# ==================================================

print("\n" + "=" * 50)
print("FINAL SEGMENTATION RESULTS")
print("=" * 50)

print(
    f"Test Images : {len(X_test)}"
)

print(
    f"Accuracy    : {accuracy:.4f}"
)

print(
    f"Precision   : {precision:.4f}"
)

print(
    f"Recall      : {recall:.4f}"
)

print(
    f"Dice        : {dice:.4f}"
)

print(
    f"IoU         : {iou:.4f}"
)

print("=" * 50)


# ==================================================
# Save Metrics
# ==================================================

metrics_file = os.path.join(

    OUTPUT_DIR,

    "segmentation_metrics.txt"

)


with open(

    metrics_file,

    "w"

) as f:


    f.write(
        "VisionGuard Segmentation Results\n"
    )

    f.write(
        "================================\n"
    )

    f.write(
        f"Test Images : {len(X_test)}\n"
    )

    f.write(
        f"Accuracy    : {accuracy:.4f}\n"
    )

    f.write(
        f"Precision   : {precision:.4f}\n"
    )

    f.write(
        f"Recall      : {recall:.4f}\n"
    )

    f.write(
        f"Dice        : {dice:.4f}\n"
    )

    f.write(
        f"IoU         : {iou:.4f}\n"
    )


# ==================================================
# Generate Visual Comparisons
# ==================================================

print("\nSaving visual comparisons...")


NUM_VISUALS = min(

    10,

    len(X_test)

)


for i in range(NUM_VISUALS):


    # ==================================================
    # Original Image
    # ==================================================

    original = (

        X_test[i] * 255

    ).astype(
        np.uint8
    )


    original = cv2.cvtColor(

        original,

        cv2.COLOR_RGB2BGR

    )


    # ==================================================
    # Ground Truth Mask
    # ==================================================

    ground_truth = (

        y_test[i, :, :, 0] * 255

    ).astype(
        np.uint8
    )


    # ==================================================
    # Predicted Mask
    # ==================================================

    predicted = (

        predictions_binary[
            i,
            :,
            :,
            0
        ] * 255

    ).astype(
        np.uint8
    )


    # ==================================================
    # Convert Masks To 3 Channels
    # ==================================================

    ground_truth_color = cv2.cvtColor(

        ground_truth,

        cv2.COLOR_GRAY2BGR

    )


    predicted_color = cv2.cvtColor(

        predicted,

        cv2.COLOR_GRAY2BGR

    )


    # ==================================================
    # Combine
    # ==================================================

    comparison = np.hstack(

        [

            original,

            ground_truth_color,

            predicted_color

        ]

    )


    # ==================================================
    # Output Filename
    # ==================================================

    output_name = os.path.splitext(

        names_test[i]

    )[0]


    output_path = os.path.join(

        OUTPUT_DIR,

        output_name + "_comparison.jpg"

    )


    # ==================================================
    # Save
    # ==================================================

    cv2.imwrite(

        output_path,

        comparison

    )


    print(

        f"[{i + 1}/{NUM_VISUALS}] "
        f"{output_name}"

    )


# ==================================================
# Final Message
# ==================================================

print("\n" + "=" * 50)

print("Evaluation Completed")

print("=" * 50)

print("\nMetrics saved to:")

print(metrics_file)

print("\nVisual comparisons saved to:")

print(OUTPUT_DIR)

print("=" * 50)