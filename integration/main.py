import os
import sys
import pickle
import re

import cv2
import numpy as np

from ultralytics import YOLO

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.applications.inception_v3 import (
    InceptionV3,
    preprocess_input
)

from tensorflow.keras.preprocessing.image import (
    load_img,
    img_to_array
)


# ============================================================
# VISIONGUARD - COMPLETE INTEGRATION
# ============================================================

print("=" * 70)
print("VISIONGUARD - ROAD SAFETY ANALYSIS")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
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
    "segmentation"
)

YOLO_MODEL = os.path.join(
    BASE_DIR,
    "yolo11n.pt"
) 

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SEGMENTATION_OUTPUT_DIR, exist_ok=True)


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

    print("Expected image:")
    print(IMAGE_PATH)

    sys.exit(1)


print("\nInput Image:")
print(IMAGE_PATH)


# ============================================================
# LOAD SEGMENTATION MODEL
# ============================================================

print("\n" + "=" * 70)
print("1. LOADING SEGMENTATION MODEL")
print("=" * 70)

print("Loading U-Net...")

segmentation_model = load_model(
    SEGMENTATION_MODEL,
    compile=False
)

print("Segmentation model loaded successfully.")


# ============================================================
# LOAD CAPTIONING MODEL
# ============================================================

print("\n" + "=" * 70)
print("2. LOADING CAPTIONING MODEL")
print("=" * 70)

print("Loading caption model...")

caption_model = load_model(
    CAPTION_MODEL,
    compile=False
)

print("Caption model loaded successfully.")


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("Loading tokenizer...")

with open(TOKENIZER_FILE, "rb") as f:

    tokenizer = pickle.load(f)


index_word = {
    index: word
    for word, index in tokenizer.word_index.items()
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
# LOAD YOLO OBJECT DETECTION MODEL
# ============================================================

print("Loading YOLO object detector...")

yolo_model = YOLO(
    YOLO_MODEL
)

print("YOLO object detector loaded successfully.")


# ============================================================
# CAPTION SETTINGS
# ============================================================

MAX_LENGTH = 117


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(image_path):

    image = load_img(
        image_path,
        target_size=(299, 299)
    )

    image = img_to_array(image)

    image = np.expand_dims(
        image,
        axis=0
    )

    image = preprocess_input(image)

    feature = cnn.predict(
        image,
        verbose=0
    )

    return feature


# ============================================================
# GENERATE CAPTION
# ============================================================
def generate_caption(feature):

    caption = "startseq"
    generated_words = []

    for _ in range(MAX_LENGTH):

        sequence = tokenizer.texts_to_sequences(
            [caption]
        )[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=MAX_LENGTH
        )

        prediction = caption_model.predict(
            [feature, sequence],
            verbose=0
        )[0]

        candidate_indices = np.argsort(prediction)[::-1]

        word = None

        for predicted_index in candidate_indices:

            candidate = index_word.get(
                predicted_index
            )

            if candidate is None:
                continue

            # Stop at end token
            if candidate == "endseq":
                word = candidate
                break

            # Avoid immediate repetition
            if (
                generated_words
                and candidate == generated_words[-1]
            ):
                continue

            # Avoid repeating recent words
            if candidate in generated_words[-5:]:
                continue

            # Avoid repeating phrases
            if len(generated_words) >= 3:

                last_three = generated_words[-3:]

                if candidate == last_three[-1]:
                    continue

            word = candidate
            break

        if word is None:
            break

        caption += " " + word

        if word == "endseq":
            break

        generated_words.append(word)

        # Stop after a reasonable caption length
        if len(generated_words) >= 35:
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

# ============================================================
# SEGMENTATION
# ============================================================

def generate_segmentation(image_path):

    image = cv2.imread(
        image_path
    )

    if image is None:

        raise ValueError(
            "Unable to read input image."
        )

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    original = image_rgb.copy()

    resized = cv2.resize(
        image_rgb,
        (128, 128)
    )

    normalized = (
        resized.astype(
            np.float32
        ) / 255.0
    )

    input_image = np.expand_dims(
        normalized,
        axis=0
    )

    prediction = segmentation_model.predict(
        input_image,
        verbose=0
    )[0]

    mask = prediction[:, :, 0]

    binary_mask = (
        mask > 0.45
    ).astype(
        np.uint8
    )

    # Resize mask back to original size
    binary_mask = cv2.resize(
        binary_mask,
        (
            original.shape[1],
            original.shape[0]
        ),
        interpolation=cv2.INTER_NEAREST
    )

    # Create visualization
    mask_image = (
        binary_mask * 255
    ).astype(
        np.uint8
    )

    # Green overlay for detected road region
    overlay = original.copy()

    overlay[
        binary_mask == 1
    ] = [0, 255, 0]

    visualization = cv2.addWeighted(
        original,
        0.7,
        overlay,
        0.3,
        0
    )

    # Save mask
    mask_path = os.path.join(
        SEGMENTATION_OUTPUT_DIR,
        "road_mask.png"
    )

    cv2.imwrite(
        mask_path,
        mask_image
    )

    # Save visualization
    visualization_path = os.path.join(
        SEGMENTATION_OUTPUT_DIR,
        "road_segmentation.png"
    )

    cv2.imwrite(
        visualization_path,
        cv2.cvtColor(
            visualization,
            cv2.COLOR_RGB2BGR
        )
    )

    return (
        binary_mask,
        mask_path,
        visualization_path
    )

# ============================================================
# OBJECT DETECTION
# ============================================================

def detect_objects(image_path):

    results = yolo_model.predict(
        source=image_path,
        conf=0.50,
        verbose=False
    )

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = yolo_model.names[class_id]

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class": class_name,
                "confidence": confidence,
                "bbox": [
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2)
                ]
            })

    return detections

# ============================================================
# SPATIAL ROAD-SAFETY ANALYSIS
# ============================================================

def analyze_object_position(detection, binary_mask):

    x1, y1, x2, y2 = detection["bbox"]

    height, width = binary_mask.shape

    # Keep coordinates inside image boundaries
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    # --------------------------------------------------------
    # Bottom-center point of object
    # --------------------------------------------------------

    center_x = int((x1 + x2) / 2)
    bottom_y = int(y2)

    # --------------------------------------------------------
    # Check a small region around the object's contact point
    # --------------------------------------------------------

    radius_x = 10
    radius_y = 10

    left = max(0, center_x - radius_x)
    right = min(width, center_x + radius_x + 1)

    top = max(0, bottom_y - radius_y)
    bottom = min(height, bottom_y + 1)

    region = binary_mask[
        top:bottom,
        left:right
    ]

    if region.size == 0:
        return 0.0

    # --------------------------------------------------------
    # Calculate road presence around contact point
    # --------------------------------------------------------

    road_pixels = np.sum(
        region == 1
    )

    total_pixels = region.size

    road_ratio = (
        road_pixels / total_pixels
    )

    return float(road_ratio)

# ============================================================
# HAZARD DETECTION
# ============================================================

def detect_hazards(detections, caption):

    hazards = []

    # --------------------------------------------------------
    # Analyze YOLO detected objects
    # --------------------------------------------------------

    for detection in detections:

        object_class = detection["class"]
        confidence = detection["confidence"]
        road_ratio = detection.get("road_ratio", 0.0)

        # Ignore low-confidence detections
        if confidence < 0.50:
            continue

        # ----------------------------------------------------
        # Pedestrian
        # ----------------------------------------------------

        if object_class == "person":

            hazards.append(
                "Pedestrian detected"
            )

        # ----------------------------------------------------
        # Bus
        # ----------------------------------------------------

        elif object_class == "bus":

            hazards.append(
                "Bus ahead"
            )

        # ----------------------------------------------------
        # Other vehicles
        # ----------------------------------------------------

        elif object_class in [
            "car",
            "truck",
            "motorcycle",
            "motorbike"
        ]:

            hazards.append(
                "Vehicle ahead"
            )

        # ----------------------------------------------------
        # Traffic light
        # ----------------------------------------------------

        elif object_class == "traffic light":

            hazards.append(
                "Traffic signal detected"
            )

    # --------------------------------------------------------
    # Remove duplicate hazards
    # --------------------------------------------------------

    hazards = list(
        dict.fromkeys(hazards)
    )

    # --------------------------------------------------------
    # Caption-based red-light detection
    # --------------------------------------------------------

    text = caption.lower()

    if (
        "red light" in text
        or "red signal" in text
    ):

        hazards.append(
            "Red traffic light"
        )

    # --------------------------------------------------------
    # Remove duplicates again
    # --------------------------------------------------------

    hazards = list(
        dict.fromkeys(hazards)
    )

    return hazards



# ============================================================
# RISK LEVEL
# ============================================================

def calculate_risk(hazards):

    hazard_set = set(hazards)

    # --------------------------------------------------------
    # HIGH RISK
    # --------------------------------------------------------

    if (
        "Pedestrian detected" in hazard_set
        and "Vehicle ahead" in hazard_set
    ):
        return "HIGH"

    if (
        "Pedestrian detected" in hazard_set
        and "Bus ahead" in hazard_set
    ):
        return "HIGH"

    if (
        "Red traffic light" in hazard_set
        and "Vehicle ahead" in hazard_set
    ):
        return "HIGH"

    # --------------------------------------------------------
    # MEDIUM RISK
    # --------------------------------------------------------

    if len(hazard_set) >= 2:
        return "MEDIUM"

    # --------------------------------------------------------
    # LOW RISK
    # --------------------------------------------------------

    if len(hazard_set) == 1:
        return "LOW"

    # --------------------------------------------------------
    # SAFE
    # --------------------------------------------------------

    return "SAFE"


# ============================================================
# SAVE CAPTION
# ============================================================

def save_caption(caption):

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

    return caption_file


# ============================================================
# SAVE HAZARD REPORT
# ============================================================

def save_hazard_report(
    caption,
    hazards,
    risk_level
):

    hazard_file = os.path.join(
        OUTPUT_DIR,
        "hazard.txt"
    )

    with open(
        hazard_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "VISIONGUARD HAZARD REPORT\n"
        )

        f.write(
            "=" * 40 + "\n\n"
        )

        f.write(
            f"Risk Level : {risk_level}\n\n"
        )

        f.write(
            "Generated Caption:\n"
        )

        f.write(
            caption + "\n\n"
        )

        f.write(
            "Detected Hazards:\n"
        )

        if hazards:

            for hazard in hazards:

                f.write(
                    f"- {hazard}\n"
                )

        else:

            f.write(
                "No hazards detected.\n"
            )

    return hazard_file


# ============================================================
# RUN SEGMENTATION
# ============================================================

print("\n" + "=" * 70)
print("3. ROAD SEGMENTATION")
print("=" * 70)

print("Generating road mask...")

(
    binary_mask,
    mask_path,
    segmentation_path
) = generate_segmentation(
    IMAGE_PATH
)

road_pixels = np.sum(
    binary_mask
)

total_pixels = binary_mask.size

road_percentage = (
    road_pixels /
    total_pixels
) * 100

print(
    f"Road region detected: "
    f"{road_percentage:.2f}%"
)

print(
    f"Mask saved to:\n{mask_path}"
)

print(
    f"Visualization saved to:\n"
    f"{segmentation_path}"
)


# ============================================================
# RUN CAPTIONING
# ============================================================

print("\n" + "=" * 70)
print("4. IMAGE CAPTIONING")
print("=" * 70)

print("Extracting image features...")

feature = extract_features(
    IMAGE_PATH
)

print("Generating caption...")

caption = generate_caption(
    feature
)

caption_file = save_caption(
    caption
)

print("\nGenerated Caption:")
print("-" * 70)
print(caption)

print(
    f"\nCaption saved to:\n"
    f"{caption_file}"
)

# ============================================================
# RUN OBJECT DETECTION
# ============================================================

print("\n" + "=" * 70)
print("5. OBJECT DETECTION")
print("=" * 70)

print("Detecting road-scene objects...")

detections = detect_objects(
    IMAGE_PATH
)

# ============================================================
# ANALYZE OBJECT POSITIONS
# ============================================================

for detection in detections:

    road_ratio = analyze_object_position(
        detection,
        binary_mask
    )

    detection["road_ratio"] = road_ratio


if detections:

    for detection in detections:
        print(
             f"• {detection['class']} "
             f"| Confidence: "
             f"{detection['confidence']:.2f} "
             f"| Road overlap: "
             f"{detection['road_ratio']:.2f}"
            )

else:

    print("• No objects detected")



# ============================================================
# RUN HAZARD DETECTION
# ============================================================

print("\n" + "=" * 70)
print("6. HAZARD DETECTION")
print("=" * 70)

hazards = detect_hazards(
    detections,caption
)

risk_level = calculate_risk(
    hazards
)

print("\nDetected Hazards:")

if hazards:

    for hazard in hazards:

        print(
            "•",
            hazard
        )

else:

    print(
        "• No hazards detected"
    )


# ============================================================
# SAVE HAZARD REPORT
# ============================================================

hazard_file = save_hazard_report(
    caption,
    hazards,
    risk_level
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("VISIONGUARD FINAL RESULT")
print("=" * 70)

print(
    "\nRisk Level :",
    risk_level
)

print(
    "\nRoad Coverage :",
    f"{road_percentage:.2f}%"
)

print(
    "\nCaption:")
print(
    caption
)

print("\nHazards:")

if hazards:

    for hazard in hazards:

        print(
            "•",
            hazard
        )

else:

    print(
        "• None"
    )

print("\n" + "=" * 70)

print("Output Files:")
print(
    "Caption :",
    caption_file
)

print(
    "Hazards :",
    hazard_file
)

print(
    "Road Mask :",
    mask_path
)

print(
    "Segmentation :",
    segmentation_path
)

print("=" * 70)

print(
    "\nVisionGuard analysis completed successfully."
)