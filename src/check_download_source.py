import requests

url = "https://zenodo.org/api/records/17025661"

print("Checking dataset source...")

try:
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = response.json()

    print("\nDataset:", data["metadata"]["title"])
    print("\nAvailable files:")

    for file in data["files"]:
        print("Name:", file["key"])
        print("Size:", round(file["size"] / (1024 * 1024), 2), "MB")
        print("Download URL:", file["links"]["self"])
        print("-" * 40)

except Exception as e:
    print("Error:", e)
