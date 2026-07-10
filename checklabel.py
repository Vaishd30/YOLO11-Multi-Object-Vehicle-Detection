import os

# Update these paths if needed
train_labels = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\train\\labels"
val_labels = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\labels"


def check_yolo_labels(label_folder):
    print(f"\nChecking folder: {label_folder}\n")

    total_files = 0
    valid_files = 0
    invalid_files = 0

    for filename in os.listdir(label_folder):
        if not filename.endswith(".txt"):
            continue

        total_files += 1
        filepath = os.path.join(label_folder, filename)

        file_valid = True

        with open(filepath, "r") as f:
            lines = f.readlines()

            if len(lines) == 0:
                print(f"[EMPTY] {filename}")
                file_valid = False

            for line_num, line in enumerate(lines, start=1):
                values = line.strip().split()

                if len(values) != 5:
                    print(f"[ERROR] {filename} | Line {line_num}")
                    print(f"        Expected 5 values but found {len(values)}")
                    print(f"        Content: {line.strip()}")
                    file_valid = False

        if file_valid:
            valid_files += 1
        else:
            invalid_files += 1

    print("\nSummary")
    print("-" * 40)
    print(f"Total label files : {total_files}")
    print(f"Valid label files : {valid_files}")
    print(f"Invalid files     : {invalid_files}")


# Check both folders
check_yolo_labels(train_labels)
check_yolo_labels(val_labels)

print("\nLabel verification completed.")