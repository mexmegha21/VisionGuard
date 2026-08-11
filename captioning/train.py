import os
import pickle
import numpy as np

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense, Dropout, Embedding, LSTM, Add
from tensorflow.keras.models import Model

# ==========================================================
# Paths
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CAPTIONS_PATH = os.path.join(BASE_DIR, "captioning", "captions.pkl")
TOKENIZER_PATH = os.path.join(BASE_DIR, "captioning", "tokenizer.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "captioning", "image_features.pkl")

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_caption_model.keras"
)

# ==========================================================
# Load Files
# ==========================================================

print("Loading captions...")

with open(CAPTIONS_PATH, "rb") as f:
    captions = pickle.load(f)

print("Loading tokenizer...")

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

print("Loading image features...")

with open(FEATURES_PATH, "rb") as f:
    features = pickle.load(f)

print("Done loading!")

# ==========================================================
# Dataset Information
# ==========================================================

vocab_size = len(tokenizer.word_index) + 1

max_length = max(
    len(caption.split())
    for caption in captions.values()
)

print("Vocabulary Size :", vocab_size)
print("Maximum Caption Length :", max_length)

# ==========================================================
# Prepare Training Data
# ==========================================================

X1 = []
X2 = []
y = []

missing = []

for image_id, caption in captions.items():

    if image_id not in features:
        missing.append(image_id)
        continue

    seq = tokenizer.texts_to_sequences([caption])[0]

    for i in range(1, len(seq)):

        in_seq = seq[:i]
        out_seq = seq[i]

        in_seq = pad_sequences(
            [in_seq],
            maxlen=max_length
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

print("\n===================================")
print("Dataset Summary")
print("===================================")

print("Training Samples :", len(X1))
print("Feature Shape    :", X1.shape)
print("Sequence Shape   :", X2.shape)
print("Output Shape     :", y.shape)

print("Missing Images :", len(missing))

if missing:
    print("\nMissing Image IDs:")
    for img in missing:
        print(img)

# ==========================================================
# Build Caption Model
# ==========================================================

print("\nBuilding model...")

# Image branch
image_input = Input(shape=(2048,))
x1 = Dropout(0.5)(image_input)
x1 = Dense(256, activation="relu")(x1)

# Caption branch
caption_input = Input(shape=(max_length,))
x2 = Embedding(
    vocab_size,
    256,
    mask_zero=True
)(caption_input)

x2 = Dropout(0.5)(x2)
x2 = LSTM(256)(x2)

# Merge
decoder = Add()([x1, x2])
decoder = Dense(256, activation="relu")(decoder)

outputs = Dense(
    vocab_size,
    activation="softmax"
)(decoder)

model = Model(
    inputs=[image_input, caption_input],
    outputs=outputs
)

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

model.summary()

# ==========================================================
# Train
# ==========================================================

print("\nStarting Training...\n")

history = model.fit(
    [X1, X2],
    y,
    epochs=20,
    batch_size=32,
    verbose=1
)

# ==========================================================
# Save Model
# ==========================================================

os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

model.save(MODEL_PATH)

print("\n===================================")
print("Training Completed Successfully!")
print("===================================")
print("Model saved to:")
print(MODEL_PATH)