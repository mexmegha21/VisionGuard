import os
import pickle
import numpy as np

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

# =====================================================
# Paths
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_FILE = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_caption_model.keras"
)

TOKENIZER_FILE = os.path.join(
    BASE_DIR,
    "captioning",
    "tokenizer.pkl"
)

import sys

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

# =====================================================
# Load Model
# =====================================================

print("Loading caption model...")
model = load_model(MODEL_FILE)

print("Loading tokenizer...")

with open(TOKENIZER_FILE, "rb") as f:
    tokenizer = pickle.load(f)

# Reverse dictionary
index_word = {
    index: word
    for word, index in tokenizer.word_index.items()
}

print("Loading InceptionV3...")

cnn = InceptionV3(weights="imagenet")
cnn = Model(inputs=cnn.input, outputs=cnn.layers[-2].output)

print("Everything Loaded Successfully!")

# =====================================================
# Feature Extraction
# =====================================================

def extract_features(image_path):

    image = load_img(image_path, target_size=(299, 299))

    image = img_to_array(image)

    image = np.expand_dims(image, axis=0)

    image = preprocess_input(image)

    feature = cnn.predict(image, verbose=0)

    return feature


# =====================================================
# Caption Generator
# =====================================================

MAX_LENGTH = 117


def generate_caption(feature):

    caption = "startseq"

    for _ in range(MAX_LENGTH):

        sequence = tokenizer.texts_to_sequences([caption])[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=MAX_LENGTH
        )

        prediction = model.predict(
            [feature, sequence],
            verbose=0
        )

        predicted_index = np.argmax(prediction)

        word = index_word.get(predicted_index)

        if word is None:
            break

        caption += " " + word

        if word == "endseq":
            break

    caption = caption.replace("startseq", "")
    caption = caption.replace("endseq", "")

    return caption.strip()


# =====================================================
# Main
# =====================================================

print("\nExtracting Features...")

feature = extract_features(IMAGE_PATH)

print("Generating Caption...\n")

caption = generate_caption(feature)

print("=" * 60)
print("Generated Caption")
# Save generated caption for other modules
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

caption_file = os.path.join(OUTPUT_DIR, "caption.txt")

with open(caption_file, "w", encoding="utf-8") as f:
    f.write(caption)

print(f"\nCaption saved to:\n{caption_file}")