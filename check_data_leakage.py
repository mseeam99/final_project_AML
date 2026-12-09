import hashlib
from pathlib import Path
from PIL import Image

datasetPath = Path(__file__).resolve().parent / "processed_dataset"

def getImageHashes(folder):
    hashes = {}
    count = 0

    for path in folder.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
            continue

        with Image.open(path) as image:
            image = image.convert("RGB")
            data = str(image.size).encode() + image.tobytes()
            imageHash = hashlib.sha256(data).hexdigest()

        if imageHash not in hashes:
            hashes[imageHash] = []

        hashes[imageHash].append(str(path))
        count += 1

    if count == 0:
        raise ValueError(f"No images found in {folder}")

    print(f"{folder.name}: {count} images")

    return hashes


def checkOverlap(name1, data1, name2, data2):
    overlap = set(data1.keys()) & set(data2.keys())

    print(f"\n{name1} vs {name2}")
    print(f"Overlapping unique images: {len(overlap)}")

    for imageHash in overlap:
        print(data1[imageHash])
        print(data2[imageHash])

    if not overlap:
        print("PASS")
    else:
        print("FAIL")

    return len(overlap)


train = getImageHashes(datasetPath / "train")
valid = getImageHashes(datasetPath / "valid")
test = getImageHashes(datasetPath / "test")

trainValid = checkOverlap("Train", train, "Valid", valid)
trainTest = checkOverlap("Train", train, "Test", test)
validTest = checkOverlap("Valid", valid, "Test", test)

print("\n========== FINAL RESULT ==========")

if trainValid + trainTest + validTest == 0:
    print("PASS: No identical images across dataset splits.")
else:
    print("FAIL: Data leakage detected.")
