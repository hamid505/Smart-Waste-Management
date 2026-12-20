import os
import cv2
import numpy as np

from skimage.feature import hog, local_binary_pattern

DATASET_PATH = "data/raw/dataset-resized"
OUTPUT_PATH = "data/processed/features_v2.npz"

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

features = []
labels = []

print("\n========== IMPROVED FEATURE EXTRACTION ==========\n")

for category in CATEGORIES:

    folder_path = os.path.join(DATASET_PATH, category)

    print(f"Processing {category}...")

    for filename in os.listdir(folder_path):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(folder_path, filename)
        image = cv2.imread(image_path)

        if image is None:
            continue

        # Resize image
        image = cv2.resize(image, (96, 96))

        # Grayscale image
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # 1. HOG features
        hog_features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            transform_sqrt=True,
            block_norm="L2-Hys"
        )

        # 2. LBP texture features
        lbp = local_binary_pattern(
            gray,
            P=8,
            R=1,
            method="uniform"
        )

        lbp_hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, 12),
            range=(0, 11),
            density=True
        )

        # 3. HSV color histogram
        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

        color_features = []

        for channel in range(3):

            histogram = cv2.calcHist(
                [hsv],
                [channel],
                None,
                [16],
                [0, 256]
            )

            histogram = cv2.normalize(
                histogram,
                histogram
            )

            color_features.extend(
                histogram.flatten()
            )

        # Combine all features
        combined_features = np.concatenate([
            hog_features,
            lbp_hist,
            color_features
        ])

        features.append(combined_features)
        labels.append(category)

# Convert to arrays
X = np.array(features, dtype=np.float32)
y = np.array(labels)

# Save separately; original features remain safe
os.makedirs("data/processed", exist_ok=True)

np.savez_compressed(
    OUTPUT_PATH,
    X=X,
    y=y
)

print("\n========== RESULTS ==========")
print("Total images:", len(X))
print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)
print("Saved:", OUTPUT_PATH)

print("\nImproved feature extraction completed!")
