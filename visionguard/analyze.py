import os
import sys
import re
import pickle
import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.inception_v3 import (
    InceptionV3,
    preprocess_input
)
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from segmentation.model import build_unet


# ============================================================
# VISIONGUARD - ROAD SAFETY ANALYSIS
# ============================================================

print("=" * 70)
print("VISIONGUARD - ROAD SAFETY ANALYSIS")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

SEGMENTATION_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_segmentation_model.keras"
)

CAPTION_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_caption_model.keras"
)

TOKENIZER_FILE = os.path.join(
    BASE_DIR,
    "captioning",
    "tokenizer.pkl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

SEGMENTATION_OUTPUT_DIR = os.path.join(
    OUTPUT_DIR,
    "segmentation",
    "final"
)

os.makedirs(
    SEGMENTATION_OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# INPUT IMAGE
# ============================================================

if len(sys.argv) > 1:

    IMAGE_PATH = sys.argv[1]

else:

    IMAGE_PATH = os.path.join(
        BASE_DIR,
        "datasets",
        "captioning",
        "images",
        "dc_vehicle_captions_000001_13WxIVNH.jpg"
    )


if not os.path.exists(IMAGE_PATH):

    print("\nERROR: Input image not found.")

    print("\nExpected:")
    print(IMAGE_PATH)

    raise SystemExit


print("\nInput Image:")
print(IMAGE_PATH)


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 128

# Best threshold obtained from threshold evaluation
SEGMENTATION_THRESHOLD = 0.20

MAX_CAPTION_LENGTH = 117


# ============================================================
# LOAD SEGMENTATION MODEL
# ============================================================

print("\n" + "=" * 70)
print("1. LOADING SEGMENTATION MODEL")
print("=" * 70)

print("\nLoading U-Net...")

segmentation_model = build_unet()

segmentation_model.load_weights(
    SEGMENTATION_MODEL
)

print("Segmentation model loaded successfully.")


# ============================================================
# SEGMENTATION
# ============================================================

print("\nGenerating road mask...")

original = cv2.imread(
    IMAGE_PATH
)

if original is None:

    print("ERROR: Unable to read image.")
    raise SystemExit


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


prediction = segmentation_model.predict(
    input_image,
    verbose=0
)

prediction = prediction[0, :, :, 0]


print("\nPrediction statistics:")
print(
    f"Minimum probability : {prediction.min():.6f}"
)
print(
    f"Maximum probability : {prediction.max():.6f}"
)
print(
    f"Mean probability    : {prediction.mean():.6f}"
)

print(
    f"\nSegmentation threshold : "
    f"{SEGMENTATION_THRESHOLD:.2f}"
)


# ============================================================
# BINARY MASK
# ============================================================

binary_mask = (
    prediction >= SEGMENTATION_THRESHOLD
).astype(np.uint8)


# ============================================================
# ROAD COVERAGE
# ============================================================

road_coverage = (
    np.mean(binary_mask) * 100
)

print(
    f"Road Coverage : {road_coverage:.2f}%"
)


# ============================================================
# RESIZE MASK
# ============================================================

binary_mask_full = cv2.resize(
    binary_mask * 255,
    (
        original.shape[1],
        original.shape[0]
    ),
    interpolation=cv2.INTER_NEAREST
)


# ============================================================
# CREATE OVERLAY
# ============================================================

overlay = original.copy()

road_region = np.zeros_like(
    original
)

# Green channel
road_region[:, :, 1] = binary_mask_full

overlay = cv2.addWeighted(
    original,
    0.70,
    road_region,
    0.30,
    0
)


# ============================================================
# SAVE SEGMENTATION RESULTS
# ============================================================

base_name = os.path.splitext(
    os.path.basename(IMAGE_PATH)
)[0]

original_file = os.path.join(
    SEGMENTATION_OUTPUT_DIR,
    f"{base_name}_original.jpg"
)

mask_file = os.path.join(
    SEGMENTATION_OUTPUT_DIR,
    f"{base_name}_road_mask.png"
)

overlay_file = os.path.join(
    SEGMENTATION_OUTPUT_DIR,
    f"{base_name}_road_overlay.jpg"
)


cv2.imwrite(
    original_file,
    original
)

cv2.imwrite(
    mask_file,
    binary_mask_full
)

cv2.imwrite(
    overlay_file,
    overlay
)


print("\nSegmentation results saved.")


# ============================================================
# LOAD CAPTION MODEL
# ============================================================

print("\n" + "=" * 70)
print("2. IMAGE CAPTIONING")
print("=" * 70)

print("\nLoading caption model...")

caption_model = load_model(
    CAPTION_MODEL,
    compile=False
)

print("Caption model loaded successfully.")


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("Loading tokenizer...")

with open(
    TOKENIZER_FILE,
    "rb"
) as f:

    tokenizer = pickle.load(f)


index_word = {
    index: word
    for word, index
    in tokenizer.word_index.items()
}


print("Tokenizer loaded successfully.")


# ============================================================
# LOAD INCEPTIONV3
# ============================================================

print("Loading InceptionV3...")

cnn = InceptionV3(
    weights="imagenet"
)

cnn = Model(
    inputs=cnn.input,
    outputs=cnn.layers[-2].output
)

print("InceptionV3 loaded successfully.")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

print("\nExtracting image features...")


def extract_features(image_path):

    image = load_img(
        image_path,
        target_size=(299, 299)
    )

    image = img_to_array(
        image
    )

    image = np.expand_dims(
        image,
        axis=0
    )

    image = preprocess_input(
        image
    )

    feature = cnn.predict(
        image,
        verbose=0
    )

    return feature


feature = extract_features(
    IMAGE_PATH
)


# ============================================================
# CAPTION GENERATION
# ============================================================

print("Generating caption...")


def generate_caption(feature):

    caption = "startseq"

    for _ in range(
        MAX_CAPTION_LENGTH
    ):

        sequence = tokenizer.texts_to_sequences(
            [caption]
        )[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=MAX_CAPTION_LENGTH
        )

        prediction = caption_model.predict(
            [feature, sequence],
            verbose=0
        )

        predicted_index = int(
            np.argmax(prediction)
        )

        word = index_word.get(
            predicted_index
        )

        if word is None:
            break

        caption += " " + word

        if word == "endseq":
            break

    caption = caption.replace(
        "startseq",
        ""
    )

    caption = caption.replace(
        "endseq",
        ""
    )

    return caption.strip()


caption = generate_caption(
    feature
)


print("\nGenerated Caption:")
print(caption)


# ============================================================
# SAVE CAPTION
# ============================================================

caption_file = os.path.join(
    OUTPUT_DIR,
    "caption.txt"
)

with open(
    caption_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(caption)


# ============================================================
# HAZARD DETECTION
# ============================================================

print("\n" + "=" * 70)
print("3. HAZARD DETECTION")
print("=" * 70)


text = caption.lower()

hazards = []


# ------------------------------------------------------------
# Helper function
# ------------------------------------------------------------

def contains_negative_context(
    text,
    word
):

    negative_patterns = [
        f"no {word}",
        f"no {word}s",
        f"not {word}",
        f"without {word}",
        f"there are no {word}",
        f"there is no {word}"
    ]

    for pattern in negative_patterns:

        if pattern in text:
            return True

    return False


# ------------------------------------------------------------
# Pedestrian
# ------------------------------------------------------------

if (
    ("pedestrian" in text or "pedestrians" in text)
    and not contains_negative_context(
        text,
        "pedestrian"
    )
):

    hazards.append(
        "Pedestrian detected"
    )


# ------------------------------------------------------------
# Bus
# ------------------------------------------------------------

if (
    ("bus" in text)
    and not contains_negative_context(
        text,
        "bus"
    )
):

    hazards.append(
        "Bus ahead"
    )


# ------------------------------------------------------------
# Vehicle
# ------------------------------------------------------------

vehicle_detected = (
    "car" in text
    or "vehicle" in text
    or "van" in text
    or "truck" in text
)

vehicle_negative = (
    "no other vehicles" in text
    or "no vehicles" in text
    or "no other vehicle" in text
)

if vehicle_detected and not vehicle_negative:

    hazards.append(
        "Vehicle ahead"
    )


# ------------------------------------------------------------
# Traffic signal
# ------------------------------------------------------------

if (
    "traffic signal" in text
    or "traffic light" in text
):

    if (
        "no traffic signal" not in text
        and "no traffic light" not in text
    ):

        hazards.append(
            "Traffic signal detected"
        )


# ------------------------------------------------------------
# Red light
# ------------------------------------------------------------

if (
    "red light" in text
    or "red traffic light" in text
):

    hazards.append(
        "Red traffic light"
    )


# ============================================================
# REMOVE DUPLICATES
# ============================================================

hazards = list(
    dict.fromkeys(hazards)
)


# ============================================================
# RISK ASSESSMENT
# ============================================================

if (
    "Pedestrian detected" in hazards
    and "Red traffic light" in hazards
):

    risk_level = "HIGH"

elif len(hazards) >= 2:

    risk_level = "MEDIUM"

elif len(hazards) == 1:

    risk_level = "LOW"

else:

    risk_level = "SAFE"


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("4. FINAL VISIONGUARD RESULT")
print("=" * 70)

print(
    f"\nRisk Level : {risk_level}"
)

print(
    f"Road Coverage : {road_coverage:.2f}%"
)

print(
    f"Segmentation Threshold : "
    f"{SEGMENTATION_THRESHOLD:.2f}"
)

print("\nHazards:")

if hazards:

    for hazard in hazards:

        print(
            f"• {hazard}"
        )

else:

    print(
        "• No hazards detected"
    )


# ============================================================
# SAVE FINAL REPORT
# ============================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "visionguard_report.txt"
)


with open(
    report_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "VISIONGUARD - ROAD SAFETY ANALYSIS\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        f"Input Image : {IMAGE_PATH}\n\n"
    )

    f.write(
        f"Segmentation Threshold : "
        f"{SEGMENTATION_THRESHOLD:.2f}\n"
    )

    f.write(
        f"Road Coverage : "
        f"{road_coverage:.2f}%\n\n"
    )

    f.write(
        f"Risk Level : "
        f"{risk_level}\n\n"
    )

    f.write(
        "Hazards:\n"
    )

    if hazards:

        for hazard in hazards:

            f.write(
                f"• {hazard}\n"
            )

    else:

        f.write(
            "• No hazards detected\n"
        )

    f.write(
        "\nGenerated Caption:\n"
    )

    f.write(
        caption
    )

    f.write(
        "\n"
    )


# ============================================================
# COMPLETED
# ============================================================

print("\n" + "=" * 70)
print("VISIONGUARD ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nOutput files:")

print(
    f"Road Mask   : {mask_file}"
)

print(
    f"Road Overlay: {overlay_file}"
)

print(
    f"Caption     : {caption_file}"
)

print(
    f"Final Report: {report_file}"
)

print("=" * 70)