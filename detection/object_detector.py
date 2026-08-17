from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Test image
image_path = "datasets/segmentation/images/0001TP_006750.png"

# Run detection
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True,
    show=False
)

print("\n" + "=" * 60)
print("VISIONGUARD - OBJECT DETECTION TEST")
print("=" * 60)

for result in results:

    if result.boxes is None:
        print("No objects detected.")
        continue

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        print(
            f"Detected: {class_name} "
            f"| Confidence: {confidence:.2f}"
        )

print("=" * 60)
print("Object detection completed.")
print("=" * 60)