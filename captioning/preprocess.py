import os
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer

# =====================================================
# Project Paths
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CAPTION_FOLDER = os.path.join(
    BASE_DIR,
    "datasets",
    "captioning",
    "captions"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "captioning",
    "captions.pkl"
)

TOKENIZER_FILE = os.path.join(
    BASE_DIR,
    "captioning",
    "tokenizer.pkl"
)

# =====================================================
# Check folders
# =====================================================

print("Caption Folder :", CAPTION_FOLDER)

if not os.path.exists(CAPTION_FOLDER):
    raise FileNotFoundError(
        f"\nFolder not found:\n{CAPTION_FOLDER}"
    )

# =====================================================
# Read all caption files
# =====================================================

captions = {}

print("\nReading captions...\n")

files = sorted(os.listdir(CAPTION_FOLDER))

for file in files:

    if not file.endswith(".txt"):
        continue

    path = os.path.join(CAPTION_FOLDER, file)

    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if len(text) == 0:
        continue

    parts = text.split(maxsplit=1)

    if len(parts) < 2:
        continue

    image_name = parts[0]
    caption = parts[1].lower()

    captions[image_name] = caption

print(f"Loaded {len(captions)} captions")

# =====================================================
# Tokenizer
# =====================================================

tokenizer = Tokenizer(oov_token="<unk>")
tokenizer.fit_on_texts(captions.values())

print("Vocabulary Size :", len(tokenizer.word_index))

# =====================================================
# Save tokenizer
# =====================================================

with open(TOKENIZER_FILE, "wb") as f:
    pickle.dump(tokenizer, f)

# =====================================================
# Save captions
# =====================================================

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(captions, f)

print("\nFiles Saved Successfully\n")

print("Tokenizer :", TOKENIZER_FILE)
print("Captions  :", OUTPUT_FILE)