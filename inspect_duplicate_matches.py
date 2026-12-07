
import pandas as pd
from pathlib import Path
from src.config import BASE_DIR

csv_path = (
    BASE_DIR / "dataset" / "processed" /
    "clinical_reports.csv"
)

df = pd.read_csv(csv_path)

print("\n===== ORIGINAL REPORT REFERENCES =====")

for report_id in [10, 100, 1011, 1012]:

    report = df[df["report_id"] == report_id]

    if not report.empty:
        print(f"\nReport ID: {report_id}")
        print("Image references:")
        print(report.iloc[0]["image_references"])

print("\n===== LOCAL IMAGE FILENAMES =====")

image_dir = (
    BASE_DIR / "dataset" / "images" /
    "archive" / "images" / "images_normalized"
)

for image in sorted(image_dir.glob("*")):
    if image.is_file() and any(
        image.name.startswith(str(x) + "_")
        for x in [10, 100, 1011, 1012]
    ):
        print(image.name)

print("\n===== INSPECTION COMPLETED =====")
