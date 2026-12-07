
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matched_multimodal_dataset.csv"
)

df = pd.read_csv(DATA_FILE)

print("\n===== FINAL DATASET QUALITY CHECK =====")

print("Total image-text pairs:", len(df))
print("Unique reports:", df["report_id"].nunique())
print("Unique image filenames:", df["filename"].nunique())

print("\nProjection distribution:")
print(df["projection"].value_counts(dropna=False))

print("\nMissing values:")
print(df.isnull().sum())

print("\n===== IMPRESSION EXAMPLES =====")
print(df["impression"].dropna().head(15).to_string(index=False))

print("\n===== MOST COMMON IMPRESSIONS =====")
print(df["impression"].value_counts().head(20).to_string())

print("\n===== MOST COMMON PROBLEMS =====")
print(df["Problems"].value_counts().head(20).to_string())

print("\n===== MOST COMMON MeSH TERMS =====")
print(df["MeSH"].value_counts().head(20).to_string())

print("\n===== DUPLICATE CHECK =====")
print("Duplicate image filenames:", df["filename"].duplicated().sum())
print("Duplicate report-image pairs:",
      df.duplicated(["report_id", "filename"]).sum())

print("\n===== CHECK COMPLETED =====")
