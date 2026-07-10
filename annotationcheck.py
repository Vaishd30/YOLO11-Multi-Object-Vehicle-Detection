import os
import random
import cv2

# ==========================
# Paths
# ==========================

image_folder = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\train\\images"
label_folder = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\train\\labels"

output_folder = "visualization_output"
os.makedirs(output_folder, exist_ok=True)

# ==========================
# Class names
# ==========================

class_names = [
    "car",
    "threewheel",
    "bus",
    "truck",
    "motorbike",
    "van"
]

# ==========================
# Select random images
# ==========================

image_files = [
    f for f in os.listdir(image_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

random.shuffle(image_files)

num_images = min(20, len(image_files))

for image_name in image_files[:num_images]:

    image_path = os.path.join(image_folder, image_name)
    label_path = os.path.join(
        label_folder,
        os.path.splitext(image_name)[0] + ".txt"
    )

    image = cv2.imread(image_path)

    if image is None:
        continue

    h, w = image.shape[:2]

    if os.path.exists(label_path):

        with open(label_path, "r") as f:

            for line in f:

                values = line.strip().split()

                if len(values) != 5:
                    continue

                cls = int(values[0])

                x_center = float(values[1]) * w
                y_center = float(values[2]) * h
                box_width = float(values[3]) * w
                box_height = float(values[4]) * h

                x1 = int(x_center - box_width / 2)
                y1 = int(y_center - box_height / 2)
                x2 = int(x_center + box_width / 2)
                y2 = int(y_center + box_height / 2)

                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                label = class_names[cls]

                cv2.putText(
                    image,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    save_path = os.path.join(output_folder, image_name)

    cv2.imwrite(save_path, image)

print("Done!")
print(f"Images saved to: {output_folder}")