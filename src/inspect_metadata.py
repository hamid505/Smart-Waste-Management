from pathlib import Path
import pandas as pd

root = Path("data/raw/additional-waste/extracted")

readme = next(root.rglob("README.txt"), None)
csv_file = next(root.rglob("Metadata.csv"), None)

if readme:
    print("========== README ==========")
    print(readme.read_text(encoding="utf-8", errors="ignore"))

if csv_file:
    print("\n========== METADATA ==========")
    df = pd.read_csv(csv_file)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\nDataset shape:", df.shape)
