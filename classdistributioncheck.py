import os
from collections import Counter
import matplotlib.pyplot as plt

# ==========================
# Label folder paths
# ==========================
train_labels = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\train\\labels"
val_labels = r"C:\\Users\\Vaishnavi\\yoloobjdet\\archive\\vehicle dataset\\valid\\labels"

# Class names
class_names = {
    0: "car",
    1: "threewheel",
    2: "bus",
    3: "truck",
    4: "motorbike",
    5: "van"
}

# Counter for all classes
class_counter = Counter()

# Total label files
total_files = 0

# ==========================
# Count objects
# ==========================
for folder in [train_labels, val_labels]:

    for file in os.listdir(folder):

        if not file.endswith(".txt"):
            continue

        total_files += 1

        filepath = os.path.join(folder, file)

        with open(filepath, "r") as f:

            for line in f:

                values = line.strip().split()

                if len(values) != 5:
                    continue

                class_id = int(values[0])
                class_counter[class_id] += 1

# ==========================
# Print results
# ==========================

print("=" * 40)
print("CLASS DISTRIBUTION")
print("=" * 40)

total_objects = sum(class_counter.values())

print(f"\nTotal Label Files : {total_files}")
print(f"Total Objects     : {total_objects}\n")

print("{:<15} {:<15} {:<10}".format("Class", "Objects", "Percentage"))
print("-" * 40)

for class_id in sorted(class_names.keys()):

    count = class_counter[class_id]

    percentage = (count / total_objects) * 100 if total_objects > 0 else 0

    print("{:<15} {:<15} {:.2f}%".format(
        class_names[class_id],
        count,
        percentage
    ))

# ==========================
# Plot graph
# ==========================

classes = [class_names[i] for i in sorted(class_names.keys())]
counts = [class_counter[i] for i in sorted(class_names.keys())]

plt.figure(figsize=(8,5))
plt.bar(classes, counts)

plt.title("Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Objects")

for i, value in enumerate(counts):
    plt.text(i, value, str(value), ha='center', va='bottom')

plt.tight_layout()
plt.show()