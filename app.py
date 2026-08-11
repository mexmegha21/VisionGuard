import os
import sys
import shutil
import subprocess

from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

PYTHON = sys.executable


@app.route("/", methods=["GET", "POST"])
def home():

    caption = ""
    risk = ""

    image = None
    overlay = None

    if request.method == "POST":

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html")

        filename = file.filename

        upload_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(upload_path)

        # -----------------------------
        # Copy image for Captioning
        # -----------------------------
        caption_image = os.path.join(
            BASE_DIR,
            "datasets",
            "captioning",
            "images",
            "dc_vehicle_captions_000001_13WxIVNH.jpg"
        )

        shutil.copy(upload_path, caption_image)

        # -----------------------------
        # Copy image for Segmentation
        # -----------------------------
        seg_image = os.path.join(
            BASE_DIR,
            "datasets",
            "segmentation",
            "images",
            "0001TP_006690.png"
        )

        shutil.copy(upload_path, seg_image)

        # -----------------------------
        # Run Captioning
        # -----------------------------
        subprocess.run(
            [PYTHON, "captioning/predict.py"]
        )

        # -----------------------------
        # Run Segmentation
        # -----------------------------
        subprocess.run(
            [PYTHON, "segmentation/predict.py"]
        )

        # Copy overlay to static folder
        overlay_source = os.path.join(
            BASE_DIR,
            "outputs",
            "overlay.png"
        )

        overlay_dest = os.path.join(
            RESULT_FOLDER,
            "overlay.png"
        )

        if os.path.exists(overlay_source):
            shutil.copy(overlay_source, overlay_dest)

        # -----------------------------
        # Run Hazard Detection
        # -----------------------------
        subprocess.run(
            [PYTHON, "hazard/detect.py"]
        )

        # -----------------------------
        # Read Caption
        # -----------------------------
        caption_file = os.path.join(
            BASE_DIR,
            "outputs",
            "caption.txt"
        )

        if os.path.exists(caption_file):
            with open(caption_file, "r", encoding="utf-8") as f:
                caption = f.read()

        # -----------------------------
        # Read Hazard Output
        # -----------------------------
        hazard_file = os.path.join(
            BASE_DIR,
            "outputs",
            "hazard.txt"
        )

        if os.path.exists(hazard_file):
            with open(hazard_file, "r", encoding="utf-8") as f:
                risk = f.read()

        image = "static/uploads/" + filename
        overlay = "static/results/overlay.png"

    return render_template(
    "index.html",
    caption=caption,
    risk=risk,
    image=image,
    overlay=overlay
)


if __name__ == "__main__":
    app.run(
        debug=False,
        use_reloader=False
    )