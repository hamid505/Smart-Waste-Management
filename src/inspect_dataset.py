import os

dataset_path = "data/raw/dataset-resized"

categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

print("\n========== DATASET INSPECTION ==========\n")

total_images = 0

for category in categories:
    folder_path = os.path.join(dataset_path, category)

    images = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    count = len(images)
    total_images += count

    print(f"{category.capitalize():12}: {count} images")

print("\n----------------------------------------")
print(f"Total images: {total_images}")
print("Dataset inspection completed!")
