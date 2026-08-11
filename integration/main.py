import os
import sys
import subprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PYTHON = sys.executable

CAPTION_IMAGE = os.path.join(
    BASE_DIR,
    "datasets",
    "captioning",
    "images",
    "dc_vehicle_captions_000001_13WxIVNH.jpg"
)

SEGMENTATION_IMAGE = os.path.join(
    BASE_DIR,
    "datasets",
    "segmentation",
    "images",
    "0001TP_006690.png"
)

print("=" * 60)
print("VisionGuard")
print("=" * 60)

# -------------------------------------------------
# STEP 1 : Captioning
# -------------------------------------------------

print("\nSTEP 1 : Image Captioning")

subprocess.run(
    [PYTHON, "captioning/predict.py", CAPTION_IMAGE],
    cwd=BASE_DIR,
    check=True
)

# -------------------------------------------------
# STEP 2 : Segmentation
# -------------------------------------------------

print("\nSTEP 2 : Road Segmentation")

subprocess.run(
    [PYTHON, "segmentation/predict.py", SEGMENTATION_IMAGE],
    cwd=BASE_DIR,
    check=True
)

# -------------------------------------------------
# STEP 3 : Hazard Detection
# -------------------------------------------------

print("\nSTEP 3 : Hazard Detection")

subprocess.run(
    [PYTHON, "hazard/detect.py"],
    cwd=BASE_DIR,
    check=True
)

print("\n" + "=" * 60)
print("VisionGuard Analysis Completed")
print("=" * 60)