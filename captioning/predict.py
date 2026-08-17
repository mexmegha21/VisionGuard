import os
import pickle
import re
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

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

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

# ============================================================
# INPUT IMAGE
# ============================================================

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

# ============================================================
# LOAD MODEL
# ============================================================

print("Loading caption model...")

model = load_model(
    MODEL_FILE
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

print("Tokenizer loaded successfully.")

# ============================================================
# REVERSE TOKENIZER
# ============================================================

index_word = {
    index: word
    for word, index in tokenizer.word_index.items()
}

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


# ============================================================
# RAW CAPTION GENERATION
# ============================================================

MAX_LENGTH = 117


def generate_raw_caption(feature):

    caption = "startseq"

    for _ in range(MAX_LENGTH):

        sequence = tokenizer.texts_to_sequences(
            [caption]
        )[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=MAX_LENGTH
        )

        prediction = model.predict(
            [feature, sequence],
            verbose=0
        )

        predicted_index = np.argmax(
            prediction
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


# ============================================================
# CAPTION CLEANING
# ============================================================

def clean_caption(caption):

    caption = caption.lower()

    # --------------------------------------------------------
    # Remove start/end tokens
    # --------------------------------------------------------

    caption = caption.replace(
        "startseq",
        ""
    )

    caption = caption.replace(
        "endseq",
        ""
    )

    # --------------------------------------------------------
    # Remove registration / number plate values
    # --------------------------------------------------------

    caption = re.sub(
        r'\b[a-z]{1,3}\d{1,4}[a-z]{0,3}\d{1,4}\b',
        '',
        caption
    )

    # Example: KL03D6472
    caption = re.sub(
        r'\b[a-z]{2}\d{2}[a-z]\d{4}\b',
        '',
        caption
    )

    # --------------------------------------------------------
    # Remove common number-plate phrases
    # --------------------------------------------------------

    caption = re.sub(
        r'(yellow number plate|number plate|registration number)',
        '',
        caption
    )

    # --------------------------------------------------------
    # Normalize spaces
    # --------------------------------------------------------

    caption = re.sub(
        r'\s+',
        ' ',
        caption
    ).strip()

    # --------------------------------------------------------
    # Split into sentences
    # --------------------------------------------------------

    sentences = re.split(
        r'[.!?]+',
        caption
    )

    cleaned_sentences = []

    seen = set()

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        # Normalize for duplicate comparison
        key = re.sub(
            r'\s+',
            ' ',
            sentence
        )

        key = key.strip()

        if key in seen:
            continue

        seen.add(key)

        cleaned_sentences.append(
            sentence
        )

    caption = ". ".join(
        cleaned_sentences
    )

    # --------------------------------------------------------
    # Remove repeated phrases
    # --------------------------------------------------------

    repeated_phrases = [
        "there are no pedestrians or other vehicles around",
        "the road is clean and empty with no other vehicles or people around",
        "the van is not visible but the visible side of the van",
        "the van's of the brand van",
        "the text force suggests its brand"
    ]

    for phrase in repeated_phrases:

        caption = caption.replace(
            phrase,
            ""
        )

    # --------------------------------------------------------
    # Normalize spaces again
    # --------------------------------------------------------

    caption = re.sub(
        r'\s+',
        ' ',
        caption
    ).strip()

    caption = caption.strip(
        " .,;:"
    )

    # --------------------------------------------------------
    # Create cleaner final description
    # --------------------------------------------------------

    useful_parts = []

    # Vehicle
    if "van" in caption:
        useful_parts.append(
            "A van is visible"
        )

    elif "vehicle" in caption:
        useful_parts.append(
            "A vehicle is visible"
        )

    # Bus
    if "blue bus" in caption:
        useful_parts.append(
            "a blue bus is parked nearby"
        )

    elif "bus" in caption:
        useful_parts.append(
            "a bus is parked nearby"
        )

    # Pedestrians
    if "no pedestrians" in caption:
        useful_parts.append(
            "no pedestrians are visible"
        )

    # Road
    if "road is clean" in caption:
        useful_parts.append(
            "the road appears clean and clear"
        )

    # Trees / environment
    if "trees" in caption:
        useful_parts.append(
            "trees are present along the roadside"
        )

    # Urban setting
    if "urban setting" in caption:
        useful_parts.append(
            "the scene appears to be an urban area"
        )

    # --------------------------------------------------------
    # If useful information was found, use it
    # --------------------------------------------------------

    if useful_parts:

        final_caption = ", ".join(
            useful_parts
        )

        final_caption = (
            final_caption[0].upper()
            + final_caption[1:]
            + "."
        )

        return final_caption

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    return caption


# ============================================================
# MAIN
# ============================================================

print("\nExtracting image features...")

feature = extract_features(
    IMAGE_PATH
)

print("Generating caption...")

raw_caption = generate_raw_caption(
    feature
)

cleaned_caption = clean_caption(
    raw_caption
)

# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 60)
print("Generated Caption")
print("=" * 60)

print(cleaned_caption)

# ============================================================
# SAVE CAPTION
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

with open(
    CAPTION_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        cleaned_caption
    )

print("\nCaption saved to:")
print(CAPTION_FILE)

print("\nCaption generation completed successfully.")