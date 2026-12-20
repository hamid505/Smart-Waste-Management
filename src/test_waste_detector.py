import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

data = np.load(
    "data/processed/waste_detection_features.npz"
)

X_test = data["X_test"]
y_test = data["y_test"]

model = joblib.load(
    "models/svm_waste_detector.joblib"
)

scaler = joblib.load(
    "models/waste_detector_scaler.joblib"
)

X_test = scaler.transform(X_test)

predictions = model.predict(X_test)

print("\n========== FINAL TEST RESULTS ==========")

accuracy = accuracy_score(y_test, predictions)

print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Not Waste", "Garbage"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nTesting completed!")
