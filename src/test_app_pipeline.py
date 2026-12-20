
import os
import cv2
import joblib
import numpy as np

from skimage.feature import hog, local_binary_pattern

model = joblib.load("models/random_forest_model_v2.joblib")
scaler = joblib.load("data/processed/scaler_v2.joblib")

categories = [
    "cardboard", "glass", "metal",
    "paper", "plastic", "trash"
]

print("\n========== FULL DATASET TEST ==========")

total = 0
correct = 0

for category in categories:

    folder = f"data/raw/dataset-resized/{category}"

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    class_correct = 0

    for filename in files:

        image_path = os.path.join(folder, filename)
        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.resize(image, (96, 96))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        hog_features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            transform_sqrt=True,
            block_norm="L2-Hys"
        )

        lbp = local_binary_pattern(
            gray, P=8, R=1, method="uniform"
        )

        lbp_hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, 12),
            range=(0, 11),
            density=True
        )

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        color_features = []

        for channel in range(3):
            hist = cv2.calcHist(
                [hsv], [channel], None, [16], [0, 256]
            )
            hist = cv2.normalize(hist, hist)
            color_features.extend(hist.flatten())

        features = np.concatenate([
            hog_features,
            lbp_hist,
            np.array(color_features)
        ]).reshape(1, -1)

        scaled = scaler.transform(features)
        prediction = model.predict(scaled)[0]

        total += 1

        if prediction == category:
            correct += 1
            class_correct += 1

    print(
        f"{category:10} | Correct: {class_correct}/{len(files)}"
    )

print("\n========== FINAL RESULTS ==========")
print(f"Total Images: {total}")
print(f"Correct Predictions: {correct}")
print(f"Wrong Predictions: {total - correct}")

if total > 0:
    print(f"Accuracy: {(correct / total) * 100:.2f}%")

print("\nTesting completed!")
