import os

# ==========================
# Dataset paths
# ==========================

train_images = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\train\\images"
train_labels = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\train\\labels"

val_images = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\images"
val_labels = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\labels"


def check_dataset(image_folder, label_folder, dataset_name):

    print(f"\n{'='*60}")
    print(f"Checking {dataset_name} Dataset")
    print(f"{'='*60}")

    # Image extensions to consider
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

    image_files = {
        os.path.splitext(f)[0]
        for f in os.listdir(image_folder)
        if f.lower().endswith(image_extensions)
    }

    label_files = {
        os.path.splitext(f)[0]
        for f in os.listdir(label_folder)
        if f.lower().endswith(".txt")
    }

    missing_labels = image_files - label_files
    missing_images = label_files - image_files

    print(f"Total Images : {len(image_files)}")
    print(f"Total Labels : {len(label_files)}")

    print("\nImages without labels :", len(missing_labels))
    if missing_labels:
        for file in sorted(missing_labels):
            print(f"  {file}")

    print("\nLabels without images :", len(missing_images))
    if missing_images:
        for file in sorted(missing_images):
            print(f"  {file}")

    if not missing_labels and not missing_images:
        print("\n✅ Dataset is perfectly matched.")
    else:
        print("\n⚠ Dataset contains missing files.")


# ==========================
# Check both datasets
# ==========================

check_dataset(train_images, train_labels, "Training")
check_dataset(val_images, val_labels, "Validation")

print("\nDataset verification completed.")