import os
import cv2

dataset_path = "data/raw/dataset-resized"

categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

print("\n========== DATASET QUALITY CHECK ==========\n")

total_images = 0
invalid_images = 0

for category in categories:

    folder = os.path.join(dataset_path, category)

    valid = 0
    invalid = 0

    for filename in os.listdir(folder):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        path = os.path.join(folder, filename)

        image = cv2.imread(path)

        if image is None:
            invalid += 1
        else:
            valid += 1

    total_images += valid
    invalid_images += invalid

    print(f"{category.capitalize()}:")
    print("Valid images:", valid)
    print("Invalid images:", invalid)
    print()

print("-----------------------------------")
print("Total valid images:", total_images)
print("Total invalid images:", invalid_images)

print("\nDataset quality check completed!")
