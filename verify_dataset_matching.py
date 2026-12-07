
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    BASE_DIR / "dataset" / "images" / "archive"
    / "images" / "images_normalized"
)

REPORT_CSV = (
    BASE_DIR / "dataset" / "processed"
    / "clinical_reports.csv"
)

def verify_dataset():

    images = list(IMAGE_DIR.glob("*.png"))
    reports = pd.read_csv(REPORT_CSV)

    print("\n===== DATASET VERIFICATION =====")

    print("Total images:", len(images))
    print("Total clinical reports:", len(reports))

    print("\nFirst 10 image filenames:")
    for image in images[:10]:
        print(image.name)

    print("\nFirst 10 report IDs:")
    print(reports["report_id"].head(10).tolist())

    print("\nFirst 5 image references:")
    print(reports["image_references"].head(5).to_string(index=False))

    print("\n===== VERIFICATION COMPLETED =====")

if __name__ == "__main__":
    verify_dataset()