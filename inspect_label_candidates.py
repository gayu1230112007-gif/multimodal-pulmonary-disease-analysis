
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matched_multimodal_dataset.csv"
)

df = pd.read_csv(DATA_FILE)

# Each report should be counted only once
reports = df.drop_duplicates(subset="report_id").copy()

print("\n===== REPORT-LEVEL LABEL ANALYSIS =====")

print("Unique reports:", len(reports))
print("Unique Problems categories:", reports["Problems"].nunique())

print("\n===== PROBLEMS CATEGORY COUNTS =====")
print(
    reports["Problems"]
    .fillna("Missing")
    .value_counts()
    .head(40)
    .to_string()
)

print("\n===== ME SH CATEGORY COUNTS =====")
print(
    reports["MeSH"]
    .fillna("Missing")
    .value_counts()
    .head(30)
    .to_string()
)

print("\n===== MULTIPLE PROBLEM ANNOTATIONS =====")
multiple = reports[
    reports["Problems"].astype(str).str.contains(";", regex=False)
]

print("Reports with multiple annotations:", len(multiple))
print(multiple[["report_id", "Problems"]].head(15).to_string(index=False))

print("\n===== ANALYSIS COMPLETED =====")
