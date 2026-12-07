
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matched_multimodal_dataset_labeled.csv"
)

df = pd.read_csv(FILE)

print("\n===== LABELLED DATASET VERIFICATION =====")

print("\nTotal image-text pairs:", len(df))

print("Unique reports:", df["report_id"].nunique())

print("Unique images:", df["filename"].nunique())

print("\nMissing values:")
print(
    df[["report_id", "filename", "image_path",
        "clinical_text", "label"]]
    .isnull()
    .sum()
)

print("\nLabel distribution:")
print(df["label_name"].value_counts())

print("\nLabel mapping:")
print(
    df.groupby("label")["label_name"]
    .unique()
)

print("\nDuplicate report-image pairs:",
      df.duplicated(["report_id", "filename"]).sum())

print("\nReports with conflicting labels:",
      (df.groupby("report_id")["label"].nunique() > 1).sum())

print("\n===== VERIFICATION COMPLETED =====")
