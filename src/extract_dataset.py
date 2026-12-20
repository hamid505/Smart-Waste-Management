import zipfile
from pathlib import Path

zip_path = Path("data/raw/additional-waste/urban_waste_dataset.zip")
extract_path = Path("data/raw/additional-waste/extracted")

extract_path.mkdir(parents=True, exist_ok=True)

print("Extracting dataset...")

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_path)

print("\nExtraction completed!")
print("Extracted location:", extract_path)

print("\nTop-level contents:")

for item in extract_path.iterdir():
    print(item.name, "(Folder)" if item.is_dir() else "(File)")
