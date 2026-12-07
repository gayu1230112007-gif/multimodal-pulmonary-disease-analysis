
import cv2
import pandas as pd
import numpy as np
from pathlib import Path

from src.config import BASE_DIR, IMAGE_SIZE


# Matching dataset file
MATCHING_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matching_candidates_corrected.csv"
)

# Folder to save processed images
OUTPUT_DIR = (
    BASE_DIR / "dataset" / "processed" /
    "images"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_images():

    print("\n===== IMAGE PREPROCESSING STARTED =====")

    if not MATCHING_FILE.exists():
        print("Matching file not found:", MATCHING_FILE)
        return

    df = pd.read_csv(MATCHING_FILE)

    print("Total images:", len(df))

    processed_count = 0
    failed_count = 0

    for index, row in df.iterrows():

        image_path = Path(row["image_path"])

        # Check whether image exists
        if not image_path.exists():
            failed_count += 1
            continue

        # Load image in grayscale
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            failed_count += 1
            continue

        # Resize image
        image = cv2.resize(image, IMAGE_SIZE)

        # Normalize pixel values between 0 and 1
        image = image.astype(np.float32) / 255.0

        # Save processed image
        output_path = OUTPUT_DIR / f"{image_path.stem}.npy"

        np.save(output_path, image)

        processed_count += 1

        if processed_count % 500 == 0:
            print("Processed:", processed_count)

    print("\n===== PREPROCESSING RESULTS =====")
    print("Successfully processed:", processed_count)
    print("Failed images:", failed_count)
    print("Output folder:", OUTPUT_DIR)

    print("\n===== IMAGE PREPROCESSING COMPLETED =====")


if __name__ == "__main__":
    preprocess_images()
