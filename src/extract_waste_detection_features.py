from pathlib import Path
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from tqdm import tqdm

ROOT = Path(
    "data/raw/additional-waste/extracted/"
    "Urban Waste Dataset for Pakistan"
)

OUTPUT = Path("data/processed/waste_detection_features.npz")

IMAGE_SIZE = (96, 96)
CATEGORIES = {
    "Garbage": 1,
    "Not garbage": 0
}

def extract_features(image):
    image = cv2.resize(image, IMAGE_SIZE)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        transform_sqrt=True,
        block_norm="L2-Hys"
    )

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist_features = []

    for channel in range(3):
        hist = cv2.calcHist(
            [hsv], [channel], None, [16], [0, 256]
        )
        cv2.normalize(hist, hist)
        hist_features.extend(hist.flatten())

    lbp = local_binary_pattern(
        gray, P=8, R=1, method="uniform"
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(11),
        range=(0, 10),
        density=True
    )

    return np.concatenate([
        hog_features,
        np.array(hist_features),
        lbp_hist
    ])

X = {}
y = {}

for split in ["train", "val", "test"]:
    features = []
    labels = []

    print(f"\nProcessing {split} dataset...")

    for category, label in CATEGORIES.items():
        folder = ROOT / split / category

        files = [
            f for f in folder.iterdir()
            if f.suffix.lower() in
            [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        ]

        for file in tqdm(files, desc=category):
            image = cv2.imread(str(file))

            if image is None:
                continue

            features.append(extract_features(image))
            labels.append(label)

    X[split] = np.array(features, dtype=np.float32)
    y[split] = np.array(labels, dtype=np.int32)

    print("Features shape:", X[split].shape)
    print("Labels shape:", y[split].shape)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT,
    X_train=X["train"],
    y_train=y["train"],
    X_val=X["val"],
    y_val=y["val"],
    X_test=X["test"],
    y_test=y["test"]
)

print("\nFeature extraction completed!")
print("Saved:", OUTPUT)
