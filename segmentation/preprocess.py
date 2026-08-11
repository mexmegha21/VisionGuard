import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_DIR = os.path.join(BASE_DIR, "datasets", "segmentation", "images")
MASK_DIR = os.path.join(BASE_DIR, "datasets", "segmentation", "masks")

print("=" * 50)
print("VisionGuard Segmentation Dataset")
print("=" * 50)

images = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".png"))
])

masks = sorted([
    f for f in os.listdir(MASK_DIR)
    if f.lower().endswith((".jpg", ".png"))
])

print(f"Images Found : {len(images)}")
print(f"Masks Found  : {len(masks)}")

missing = []

for img in images:
    if img not in masks:
        missing.append(img)

if len(missing) == 0:
    print("\n✅ All images have matching masks.")
else:
    print("\n❌ Missing Masks:")
    for m in missing:
        print(m)

print("\nSample Files:")
for i in range(min(5, len(images))):
    print(images[i])

print("\n✅ Dataset Ready!")