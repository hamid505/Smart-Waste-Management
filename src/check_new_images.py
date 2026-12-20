from pathlib import Path
import cv2

root = Path(
    "data/raw/additional-waste/extracted/"
    "Urban Waste Dataset for Pakistan"
)

extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

for split in ["train", "val", "test"]:
    print(f"\n========== {split.upper()} ==========")

    for category in ["Garbage", "Not garbage"]:
        folder = root / split / category

        valid = 0
        invalid = 0

        for file in folder.iterdir():
            if file.suffix.lower() not in extensions:
                continue

            image = cv2.imread(str(file))

            if image is not None:
                valid += 1
            else:
                invalid += 1

        print(f"{category}: Valid={valid}, Invalid={invalid}")
