import os
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# ====================================================
# Paths
# ====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CAPTIONS_FILE = os.path.join(BASE_DIR, "captioning", "captions.pkl")
TOKENIZER_FILE = os.path.join(BASE_DIR, "captioning", "tokenizer.pkl")
FEATURE_FILE = os.path.join(BASE_DIR, "captioning", "image_features.pkl")

# ====================================================
# Load Data
# ====================================================

print("Loading captions...")
with open(CAPTIONS_FILE, "rb") as f:
    captions = pickle.load(f)

print("Loading tokenizer...")
with open(TOKENIZER_FILE, "rb") as f:
    tokenizer = pickle.load(f)

print("Loading image features...")
with open(FEATURE_FILE, "rb") as f:
    features = pickle.load(f)

print("\nEverything Loaded Successfully!")

# ====================================================
# Dataset Information
# ====================================================

print(f"Captions Loaded : {len(captions)}")
print(f"Image Features  : {len(features)}")

vocab_size = len(tokenizer.word_index) + 1

max_length = max(len(caption.split()) for caption in captions.values())

print(f"Vocabulary Size : {vocab_size}")
print(f"Maximum Caption Length : {max_length}")

# ====================================================
# Prepare Training Data
# ====================================================

X1 = []
X2 = []
y = []

missing_images = []

for image_id, caption in captions.items():

    # Skip if feature is missing
    if image_id not in features:
        print(f"❌ Missing feature: {image_id}")
        missing_images.append(image_id)
        continue

    seq = tokenizer.texts_to_sequences([caption])[0]

    for i in range(1, len(seq)):

        in_seq = seq[:i]
        out_seq = seq[i]

        in_seq = pad_sequences(
            [in_seq],
            maxlen=max_length,
            padding="post"
        )[0]

        out_seq = to_categorical(
            out_seq,
            num_classes=vocab_size
        )

        X1.append(features[image_id][0])
        X2.append(in_seq)
        y.append(out_seq)

X1 = np.array(X1)
X2 = np.array(X2)
y = np.array(y)

print("\n========================================")
print("Dataset Summary")
print("========================================")

print("Training Samples :", len(X1))
print("Feature Shape    :", X1.shape)
print("Sequence Shape   :", X2.shape)
print("Output Shape     :", y.shape)

print("\nMissing Images :", len(missing_images))

if len(missing_images) > 0:
    print("\nList of Missing Image IDs:")
    for m in missing_images:
        print(m)

print("\nDataset Preparation Completed Successfully!")