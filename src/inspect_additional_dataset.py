from pathlib import Path

root = Path("data/raw/additional-waste/extracted")

print("DATASET FOLDER STRUCTURE\n")

for path in sorted(root.rglob("*")):
    if path.is_dir():
        print(f"\nFOLDER: {path.relative_to(root)}")

        images = [
            f for f in path.iterdir()
            if f.is_file() and f.suffix.lower() in
            [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        ]

        if images:
            print("Images:", len(images))

print("\nTOTAL IMAGE COUNTS BY FOLDER\n")

for folder in sorted(p for p in root.rglob("*") if p.is_dir()):
    count = sum(
        1 for f in folder.rglob("*")
        if f.is_file() and f.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    )

    if count:
        print(f"{folder.name}: {count}")
