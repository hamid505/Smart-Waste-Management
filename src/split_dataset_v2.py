import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Version 2 features
data = np.load("data/processed/features_v2.npz")

X = data["X"]
y = data["y"]

print("\n========== V2 DATASET SPLITTING ==========")

# Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save split data
os.makedirs("data/processed", exist_ok=True)

np.savez_compressed(
    "data/processed/split_data_v2.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

# Save separate scaler
joblib.dump(
    scaler,
    "data/processed/scaler_v2.joblib"
)

print("Total images:", len(X))
print("Training images:", len(X_train))
print("Testing images:", len(X_test))

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nV2 dataset splitting completed!")
