import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint

from model import build_unet

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_DIR = os.path.join(BASE_DIR, "datasets", "segmentation", "images")
MASK_DIR = os.path.join(BASE_DIR, "datasets", "segmentation", "masks")

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "visionguard_segmentation_model.keras"
)

IMG_SIZE = 128

# --------------------------------------------------
# Read Dataset
# --------------------------------------------------

images = []
masks = []

print("Loading Dataset...\n")

image_files = sorted(os.listdir(IMAGE_DIR))

for img_name in image_files:

    img_path = os.path.join(IMAGE_DIR, img_name)

    mask_name = img_name.replace(".png", "_L.png")
    mask_path = os.path.join(MASK_DIR, mask_name)

    if not os.path.exists(mask_path):
        continue

    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))

    image = image.astype(np.float32) / 255.0

    mask = mask.astype(np.float32) / 255.0
    mask = np.expand_dims(mask, axis=-1)

    images.append(image)
    masks.append(mask)

images = np.array(images, dtype=np.float32)
masks = np.array(masks, dtype=np.float32)

print("=" * 40)
print("Images :", images.shape)
print("Masks  :", masks.shape)
print("=" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    images,
    masks,
    test_size=0.2,
    random_state=42
)

print("Training Images :", len(X_train))
print("Testing Images  :", len(X_test))

print("\nBuilding Model...")

model = build_unet()

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    save_best_only=True,
    monitor="val_loss",
    verbose=1
)

print("\nStarting Training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=4,
    callbacks=[checkpoint],
    verbose=1
)

print("\n================================")
print("Training Completed")
print("================================")
print("Model Saved To:")
print(MODEL_PATH)