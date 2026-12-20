import os
import time
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

data = np.load("data/processed/split_data_v2.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\n========== RANDOM FOREST V2 TRAINING ==========")

start = time.time()
model.fit(X_train, y_train)
training_time = time.time() - start

start = time.time()
y_pred = model.predict(X_test)
prediction_time = time.time() - start

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("Training time:", round(training_time, 2), "seconds")
print("Prediction time:", round(prediction_time, 4), "seconds")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_model_v2.joblib"
)

print("\nRandom Forest V2 model saved successfully!")