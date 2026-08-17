import os
import sys
import subprocess
import re

# ============================================================
# PATH SETUP
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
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
    print("ERROR: Input image not found.")
    print(IMAGE_PATH)
    sys.exit(1)

# ============================================================
# PATHS
# ============================================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

CAPTION_FILE = os.path.join(
    OUTPUT_DIR,
    "caption.txt"
)

FINAL_REPORT = os.path.join(
    OUTPUT_DIR,
    "final_report.txt"
)

ANALYZE_SCRIPT = os.path.join(
    BASE_DIR,
    "visionguard",
    "analyze.py"
)

# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("       VISIONGUARD - FINAL ROAD SAFETY ANALYSIS")
print("=" * 60)

print("\nInput Image:")
print(IMAGE_PATH)

# ============================================================
# RUN ANALYZE.PY
# ============================================================

print("\nRunning VisionGuard analysis...")
print("-" * 60)

result = subprocess.run(
    [
        sys.executable,
        ANALYZE_SCRIPT,
        IMAGE_PATH
    ],
    capture_output=True,
    text=True
)

analysis_output = result.stdout

print(analysis_output)

if result.returncode != 0:

    print("\nERROR: VisionGuard analysis failed.")

    if result.stderr:
        print(result.stderr)

    sys.exit(1)

# ============================================================
# DEFAULT VALUES
# ============================================================

risk_level = "UNKNOWN"
road_coverage = "Unknown"
threshold = "0.20"

hazards = []

# ============================================================
# EXTRACT ROAD COVERAGE
# ============================================================

coverage_match = re.search(
    r"Road Coverage\s*:\s*([0-9.]+%?)",
    analysis_output,
    re.IGNORECASE
)

if coverage_match:
    road_coverage = coverage_match.group(1)

# ============================================================
# EXTRACT SEGMENTATION THRESHOLD
# ============================================================

threshold_match = re.search(
    r"Segmentation threshold\s*:\s*([0-9.]+)",
    analysis_output,
    re.IGNORECASE
)

if threshold_match:
    threshold = threshold_match.group(1)

# ============================================================
# EXTRACT RISK LEVEL FROM ANALYZE.PY
# ============================================================

risk_matches = re.findall(
    r"Risk Level\s*:\s*([A-Za-z]+)",
    analysis_output,
    re.IGNORECASE
)

if risk_matches:

    # Use the LAST risk value printed by analyze.py
    risk_level = risk_matches[-1].upper()

# ============================================================
# EXTRACT HAZARDS FROM ANALYZE.PY
# ============================================================

hazard_section = re.search(
    r"Hazards:\s*(.*?)(?=\n\s*$|\Z)",
    analysis_output,
    re.IGNORECASE | re.DOTALL
)

if hazard_section:

    hazard_text = hazard_section.group(1)

    for line in hazard_text.splitlines():

        line = line.strip()

        if line.startswith("•"):

            hazard = line.replace(
                "•",
                "",
                1
            ).strip()

            if hazard:
                hazards.append(hazard)

# ============================================================
# REMOVE DUPLICATE HAZARDS
# ============================================================

hazards = list(
    dict.fromkeys(hazards)
)

# ============================================================
# READ GENERATED CAPTION
# ============================================================

caption = ""

if os.path.exists(CAPTION_FILE):

    with open(
        CAPTION_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        caption = f.read().strip()

else:

    print("\nWARNING: Caption file not found.")

# ============================================================
# CREATE FINAL REPORT
# ============================================================

report = []

report.append("=" * 60)
report.append("          VISIONGUARD ROAD SAFETY REPORT")
report.append("=" * 60)

# ============================================================
# INPUT IMAGE
# ============================================================

report.append("")
report.append("INPUT IMAGE")
report.append("-" * 60)
report.append(IMAGE_PATH)

# ============================================================
# SEGMENTATION ANALYSIS
# ============================================================

report.append("")
report.append("SEGMENTATION ANALYSIS")
report.append("-" * 60)

report.append(
    f"Segmentation Threshold : {threshold}"
)

report.append(
    f"Road Coverage          : {road_coverage}"
)

# ============================================================
# HAZARD ANALYSIS
# ============================================================

report.append("")
report.append("HAZARD DETECTION")
report.append("-" * 60)

if hazards:

    for hazard in hazards:

        report.append(
            f"• {hazard}"
        )

else:

    report.append(
        "No hazards detected."
    )

# ============================================================
# RISK ASSESSMENT
# ============================================================

report.append("")
report.append("RISK ASSESSMENT")
report.append("-" * 60)

report.append(
    f"Risk Level : {risk_level}"
)

# ============================================================
# GENERATED CAPTION
# ============================================================

report.append("")
report.append("GENERATED CAPTION")
report.append("-" * 60)

if caption:

    report.append(
        caption
    )

else:

    report.append(
        "Caption unavailable."
    )

# ============================================================
# FINAL RESULT
# ============================================================

report.append("")
report.append("FINAL VISIONGUARD RESULT")
report.append("-" * 60)

report.append(
    f"Risk Level : {risk_level}"
)

if hazards:

    report.append(
        "Hazards    : " + ", ".join(hazards)
    )

else:

    report.append(
        "Hazards    : None"
    )

report.append("")
report.append("=" * 60)
report.append(
    "VisionGuard analysis completed successfully."
)
report.append("=" * 60)

final_report = "\n".join(report)

# ============================================================
# DISPLAY FINAL REPORT
# ============================================================

print("\n")
print(final_report)

# ============================================================
# SAVE FINAL REPORT
# ============================================================

with open(
    FINAL_REPORT,
    "w",
    encoding="utf-8"
) as f:

    f.write(final_report)

print("\nFinal report saved to:")
print(FINAL_REPORT)

print("=" * 60)