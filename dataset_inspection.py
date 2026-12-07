from pathlib import Path
import pandas as pd

from src.config import (
    RAW_DATA_DIR,
    IMAGE_EXTENSIONS
)

def inspect_dataset():

    print("\n========== DATASET INSPECTION ==========\n")

    if not RAW_DATA_DIR.exists():
        print("Dataset folder not found!")
        return

    all_files = [
        file for file in RAW_DATA_DIR.rglob("*")
        if file.is_file()
    ]

    images = [
        file for file in all_files
        if file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    xml_files = [
        file for file in all_files
        if file.suffix.lower() == ".xml"
    ]

    csv_files = [
        file for file in all_files
        if file.suffix.lower() == ".csv"
    ]

    text_files = [
        file for file in all_files
        if file.suffix.lower() in {".txt", ".json"}
    ]

    print("Total files:", len(all_files))
    print("Image files:", len(images))
    print("XML files:", len(xml_files))
    print("CSV files:", len(csv_files))
    print("Text/JSON files:", len(text_files))

    print("\n----- IMAGE EXAMPLES -----")

    for image in images[:10]:
        print(image.relative_to(RAW_DATA_DIR))

    print("\n----- XML EXAMPLES -----")

    for file in xml_files[:5]:
        print(file.relative_to(RAW_DATA_DIR))

    print("\n----- CSV EXAMPLES -----")

    for file in csv_files[:5]:
        print(file.relative_to(RAW_DATA_DIR))

    print("\n========================================")

if __name__ == "__main__":
    inspect_dataset()