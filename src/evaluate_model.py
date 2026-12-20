
import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

model = joblib.load("models/random_forest_model_v2.joblib")
scaler = joblib.load("data/processed/scaler_v2.joblib")

categories = [
    "cardboard", "glass", "metal",
    "paper", "plastic", "trash"
]

y_true = []
y_pred = []

for category in categories:

    folder = f"data/raw/dataset-resized/{category}"

    for filename in os.listdir(folder):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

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

        y_true.append(category)
        y_pred.append(prediction)

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_true,
    y_pred,
    labels=categories,
    zero_division=0
))

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=categories
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=categories
)

display.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Smart Waste Classification - Confusion Matrix")
plt.tight_layout()

os.makedirs("reports", exist_ok=True)
plt.savefig("reports/confusion_matrix.png")

print("\nConfusion matrix saved in reports/confusion_matrix.png")

plt.show()
