import os
import random
import cv2
from ultralytics import YOLO

# ==========================================
# Paths
# ==========================================

IMAGE_FOLDER = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\images"
LABEL_FOLDER = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\labels"

MODEL_PATH = r"C:\\Users\\Vaishnavi\\yoloobjdet\\runs\\detect\\YOLO11_Project\\Vehicle_Detection\\weights\\best.pt"

OUTPUT_FOLDER = "YOLO11_Project/GroundTruth_vs_Predictions"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ==========================================
# Class Names
# ==========================================

CLASS_NAMES = [
    "car",
    "threewheel",
    "bus",
    "truck",
    "motorbike",
    "van"
]

# ==========================================
# Load Model
# ==========================================

model = YOLO(MODEL_PATH)

# ==========================================
# Select Random Images
# ==========================================

image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

random.shuffle(image_files)

NUM_IMAGES = min(10, len(image_files))

# ==========================================
# Process Images
# ==========================================

for image_name in image_files[:NUM_IMAGES]:

    image_path = os.path.join(IMAGE_FOLDER, image_name)
    label_path = os.path.join(
        LABEL_FOLDER,
        os.path.splitext(image_name)[0] + ".txt"
    )

    image = cv2.imread(image_path)

    if image is None:
        continue

    h, w = image.shape[:2]

    # --------------------------------------
    # Draw Ground Truth (Green)
    # --------------------------------------

    if os.path.exists(label_path):

        with open(label_path, "r") as f:

            for line in f:

                cls, xc, yc, bw, bh = map(float, line.split())

                cls = int(cls)

                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    "GT: " + CLASS_NAMES[cls],
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

    # --------------------------------------
    # Draw Predictions (Red)
    # --------------------------------------

    results = model.predict(
        image,
        conf=0.25,
        verbose=False
    )

    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cls = int(box.cls[0])

            conf = float(box.conf[0])

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            label = f"Pred: {CLASS_NAMES[cls]} {conf:.2f}"

            cv2.putText(
                image,
                label,
                (x1, y2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

    # --------------------------------------
    # Save
    # --------------------------------------

    cv2.imwrite(
        os.path.join(OUTPUT_FOLDER, image_name),
        image
    )

print("Comparison images saved successfully!")
print("Output Folder:", OUTPUT_FOLDER)