import pandas as pd

results = [
    ["Random Forest V1", 70.75, 0.70, 2.50, 0.2066],
    ["Random Forest V2", 70.75, 0.70, 9.83, 0.2712],
    ["SVM V1", 69.17, 0.67, 9.27, 1.6744],
    ["SVM V2", 68.97, 0.66, 24.64, 4.5880],
    ["KNN V1", 62.45, 0.62, 0.01, 0.1291],
    ["KNN V2", 57.71, 0.57, 0.02, 0.2648]
]

df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy (%)",
        "Macro F1",
        "Training Time (seconds)",
        "Prediction Time (seconds)"
    ]
)

df = df.sort_values(
    by=["Macro F1", "Accuracy (%)"],
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(df.to_string(index=False))

df.to_csv("reports/final_model_comparison.csv", index=False)

print("\nReport saved successfully!")
