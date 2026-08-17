import os
import sys
import subprocess
import re

from flask import Flask, render_template, request

app = Flask(__name__)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "uploads"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "outputs"
)

SEGMENTATION_OUTPUT_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "segmentation"
)

STATIC_RESULT_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "results"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(SEGMENTATION_OUTPUT_FOLDER, exist_ok=True)
os.makedirs(STATIC_RESULT_FOLDER, exist_ok=True)

PYTHON = sys.executable


# ============================================================
# HOME
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    caption = ""
    risk = ""
    hazards = []

    image = None
    overlay = None

    error = ""

    if request.method == "POST":

        file = request.files.get("image")

        if file is None or file.filename == "":
            error = "Please select an image."
            return render_template(
                "index.html",
                error=error
            )

        # ----------------------------------------------------
        # Save uploaded image
        # ----------------------------------------------------

        filename = os.path.basename(file.filename)

        upload_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(upload_path)

        # ----------------------------------------------------
        # Run COMPLETE VisionGuard pipeline
        # ----------------------------------------------------

        try:

            subprocess.run(
                [
                    PYTHON,
                    os.path.join(
                        BASE_DIR,
                        "integration",
                        "main.py"
                    ),
                    upload_path
                ],
                cwd=BASE_DIR,
                check=True
            )

        except subprocess.CalledProcessError as e:

            error = (
                "VisionGuard analysis failed. "
                "Please check the terminal for details."
            )

            return render_template(
                "index.html",
                error=error
            )

        # ----------------------------------------------------
        # Read caption
        # ----------------------------------------------------

        caption_file = os.path.join(
            OUTPUT_FOLDER,
            "caption.txt"
        )

        if os.path.exists(caption_file):

            with open(
                caption_file,
                "r",
                encoding="utf-8"
            ) as f:

                caption = f.read().strip()

        # ----------------------------------------------------
        # Read hazard report
        # ----------------------------------------------------

        hazard_file = os.path.join(
            OUTPUT_FOLDER,
            "hazard.txt"
        )

        if os.path.exists(hazard_file):

            with open(
                hazard_file,
                "r",
                encoding="utf-8"
            ) as f:

                risk = f.read()

        # ----------------------------------------------------
        # Extract risk level
        # ----------------------------------------------------

        risk_match = re.search(
            r"Risk Level\s*:\s*(HIGH|MEDIUM|LOW|SAFE)",
            risk,
            re.IGNORECASE
        )

        if risk_match:

            risk_level = risk_match.group(1).upper()

        else:

            risk_level = "UNKNOWN"

        # ----------------------------------------------------
        # Extract hazards
        # ----------------------------------------------------

        for line in risk.splitlines():

            line = line.strip()

            if line.startswith("-"):

                hazard = line[1:].strip()

                if hazard:
                    hazards.append(hazard)

            elif line.startswith("•"):

                hazard = line[1:].strip()

                if hazard:
                    hazards.append(hazard)

        # ----------------------------------------------------
        # Uploaded image for HTML
        # ----------------------------------------------------

        image = (
            "static/uploads/"
            + filename
        )

        # ----------------------------------------------------
        # Segmentation visualization
        # ----------------------------------------------------

        segmentation_source = os.path.join(
            SEGMENTATION_OUTPUT_FOLDER,
            "road_segmentation.png"
        )

        if os.path.exists(segmentation_source):

            result_filename = (
                "road_segmentation.png"
            )

            segmentation_destination = os.path.join(
                STATIC_RESULT_FOLDER,
                result_filename
            )

            # Copy the generated segmentation image
            with open(
                segmentation_source,
                "rb"
            ) as src:

                with open(
                    segmentation_destination,
                    "wb"
                ) as dst:

                    dst.write(src.read())

            overlay = (
                "results/"
                + result_filename
            )

    # --------------------------------------------------------
    # Render interface
    # --------------------------------------------------------

    return render_template(
        "index.html",
        caption=caption,
        risk=risk,
        risk_level=(
            risk_level
            if request.method == "POST"
            else ""
        ),
        hazards=hazards,
        image=image,
        overlay=overlay,
        error=error
    )


# ============================================================
# RUN FLASK
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("VISIONGUARD WEB INTERFACE")
    print("=" * 60)

    print("\nStarting Flask server...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )