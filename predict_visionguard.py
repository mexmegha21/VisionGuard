import os
import sys
import subprocess

from streamlit import caption


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

SEGMENTATION_SCRIPT = os.path.join(
    BASE_DIR,
    "segmentation",
    "predict.py"
)

CAPTIONING_SCRIPT = os.path.join(
    BASE_DIR,
    "captioning",
    "predict.py"
)


# ============================================================
# INPUT IMAGE
# ============================================================

if len(sys.argv) < 2:

    print("\nERROR: Please provide an image path.")
    print("\nExample:")
    print(
        r'python predict_visionguard.py "datasets\segmentation\images\0001TP_006720.png"'
    )

    raise SystemExit


IMAGE_PATH = os.path.abspath(
    sys.argv[1]
)


# ============================================================
# CHECK IMAGE
# ============================================================

if not os.path.exists(IMAGE_PATH):

    print("\nERROR: Image not found:")
    print(IMAGE_PATH)

    raise SystemExit


# ============================================================
# CONFIGURATION
# ============================================================

SEGMENTATION_THRESHOLD = 0.45


# ============================================================
# HEADER
# ============================================================

print("\n" + "=" * 70)
print("VISIONGUARD - COMPLETE ROAD SCENE ANALYSIS")
print("=" * 70)

print("\nInput Image:")
print(IMAGE_PATH)

print("\nSegmentation Threshold:")
print(SEGMENTATION_THRESHOLD)


# ============================================================
# CAPTIONING
# ============================================================

print("\n" + "-" * 70)
print("STEP 1 - IMAGE CAPTIONING")
print("-" * 70)

print("\nRunning captioning model...\n")


caption_process = subprocess.run(
    [
        sys.executable,
        CAPTIONING_SCRIPT,
        IMAGE_PATH
    ],
    capture_output=True,
    text=True
)


print(caption_process.stdout)

if caption_process.returncode != 0:

    print("\nCaptioning failed!")

    print(caption_process.stderr)

    raise SystemExit


# ============================================================
# SEGMENTATION
# ============================================================

print("\n" + "-" * 70)
print("STEP 2 - ROAD SEGMENTATION")
print("-" * 70)

print("\nRunning segmentation model...\n")


segmentation_process = subprocess.run(
    [
        sys.executable,
        SEGMENTATION_SCRIPT,
        IMAGE_PATH,
        str(SEGMENTATION_THRESHOLD)
    ],
    capture_output=True,
    text=True
)


print(segmentation_process.stdout)

if segmentation_process.returncode != 0:

    print("\nSegmentation failed!")

    print(segmentation_process.stderr)

    raise SystemExit


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("VISIONGUARD ANALYSIS COMPLETED")
print("=" * 70)

print("\nImage:")
print(os.path.basename(IMAGE_PATH))

print("\nCaptioning:")
print("Completed successfully")

print("\nRoad Segmentation:")
print("Completed successfully")

print("\nThreshold:")
print(SEGMENTATION_THRESHOLD)

print("\nOutputs:")
print(
    os.path.join(
        BASE_DIR,
        "outputs",
        "caption.txt"
    )
)

print(
    os.path.join(
        BASE_DIR,
        "outputs",
        "segmentation_predictions"
    )
)

print("\n" + "=" * 70)
print("VisionGuard successfully analyzed the image.")
print("=" * 70)

# ============================================================
# FINAL ROAD SAFETY ANALYSIS
# ============================================================

print("\n")
print("=" * 70)
print("VISIONGUARD - ROAD SAFETY ANALYSIS")
print("=" * 70)


# ============================================================
# READ GENERATED CAPTION
# ============================================================

CAPTION_FILE = os.path.join(
    BASE_DIR,
    "outputs",
    "caption.txt"
)

caption = "No caption available."

if os.path.exists(CAPTION_FILE):

    with open(
        CAPTION_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        caption = f.read().strip()


# ============================================================
# READ SEGMENTATION RESULT
# ============================================================

image_name = os.path.splitext(
    os.path.basename(IMAGE_PATH)
)[0]

RESULT_FILE = os.path.join(
    BASE_DIR,
    "outputs",
    "segmentation_predictions",
    image_name + "_results.txt"
)


road_coverage = 0.0

if os.path.exists(RESULT_FILE):

    with open(
        RESULT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        result_text = f.read()

    # Find Road Coverage from result file
    import re

    match = re.search(
        r"Road Coverage\s*:\s*([0-9.]+)%",
        result_text
    )

    if match:

        road_coverage = float(
            match.group(1)
        )


# ============================================================
# DISPLAY SCENE
# ============================================================

print("\nScene Description:")
print(caption)


# ============================================================
# ROAD ANALYSIS
# ============================================================

print("\nRoad Analysis:")

print(
    f"Road Coverage : {road_coverage:.2f}%"
)

print(
    f"Segmentation Threshold : {SEGMENTATION_THRESHOLD:.2f}"
)


# ============================================================
# OBJECT INFORMATION
# ============================================================

caption_lower = caption.lower()

print("\nDetected Scene Information:")


vehicle_detected = False
pedestrian_detected = False


if "van" in caption_lower:

    print("✓ Van detected")
    vehicle_detected = True


if "bus" in caption_lower:

    print("✓ Bus detected")
    vehicle_detected = True


if "vehicle" in caption_lower:

    print("✓ Vehicle detected")
    vehicle_detected = True


if "pedestrian" in caption_lower:

    print("✓ Pedestrian information detected")
    pedestrian_detected = True


# ============================================================
# SAFETY INTERPRETATION
# ============================================================

print("\nSafety Interpretation:")


if vehicle_detected and pedestrian_detected:

    print(
        "⚠ Vehicles and pedestrians are present. "
        "Increased attention is recommended."
    )

elif vehicle_detected:

    print(
        "ℹ Vehicles are present in the scene. "
        "Maintain a safe distance."
    )

elif pedestrian_detected:

    print(
        "⚠ Pedestrians are present. "
        "Drivers should maintain caution."
    )

else:

    print(
        "✓ No major objects requiring immediate "
        "attention were identified."
    )


# ============================================================
# OUTPUT FILES
# ============================================================

print("\nOutput Files:")

print(
    "✓ Caption:"
)

print(
    CAPTION_FILE
)

print(
    "\n✓ Segmentation Result:"
)

print(
    RESULT_FILE
)

print(
    "\n✓ Segmentation Overlay:"
)

print(
    os.path.join(
        BASE_DIR,
        "outputs",
        "segmentation_predictions",
        image_name + "_overlay.jpg"
    )
)

print(
    "\n✓ Binary Mask:"
)

print(
    os.path.join(
        BASE_DIR,
        "outputs",
        "segmentation_predictions",
        image_name + "_mask.png"
    )
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)

print(
    "VisionGuard Road Safety Analysis Completed"
)

print("=" * 70)