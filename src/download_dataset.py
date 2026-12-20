import requests
from pathlib import Path

url = "https://zenodo.org/api/records/17025661/files/Urban%20Waste%20Dataset%20for%20Pakistan.zip/content"

output_dir = Path("data/raw/additional-waste")
output_dir.mkdir(parents=True, exist_ok=True)

zip_path = output_dir / "urban_waste_dataset.zip"

print("Starting dataset download...")

response = requests.get(url, stream=True, timeout=60)
response.raise_for_status()

total = int(response.headers.get("content-length", 0))
downloaded = 0

with open(zip_path, "wb") as file:
    for chunk in response.iter_content(chunk_size=1024 * 1024):
        if chunk:
            file.write(chunk)
            downloaded += len(chunk)

            if total:
                percent = downloaded / total * 100
                print(f"\rDownloaded: {percent:.1f}%", end="")

print("\n\nDownload completed!")
print("Saved at:", zip_path)
