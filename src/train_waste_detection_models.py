import numpy as np
import joblib
import time

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

DATA_PATH = "data/processed/waste_detection_features.npz"

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "SVM": SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced"
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        n_jobs=-1
    )
}

results = []

Path("models").mkdir(exist_ok=True)

for name, model in models.items():

    print(f"\n========== {name} ==========")

    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    val_predictions = model.predict(X_val)

    val_accuracy = accuracy_score(
        y_val, val_predictions
    )

    val_f1 = f1_score(
        y_val, val_predictions,
        average="macro"
    )

    print("Validation Accuracy:", round(val_accuracy * 100, 2), "%")
    print("Validation Macro F1:", round(val_f1, 4))
    print("Training Time:", round(train_time, 2), "seconds")

    results.append((name, val_accuracy, val_f1))

    joblib.dump(
        model,
        f"models/{name.lower().replace(' ', '_')}_waste_detector.joblib"
    )

# Save scaler
joblib.dump(scaler, "models/waste_detector_scaler.joblib")

print("\n========== MODEL COMPARISON ==========")

for name, accuracy, f1 in results:
    print(
        f"{name}: Accuracy={accuracy*100:.2f}% | "
        f"Macro F1={f1:.4f}"
    )

best_name, _, _ = max(results, key=lambda x: x[2])

print("\nBest model based on validation Macro F1:", best_name)

print("\nModel comparison completed!")
