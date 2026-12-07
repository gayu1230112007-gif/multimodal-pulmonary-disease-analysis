
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matched_multimodal_dataset_labeled.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

# Load labelled dataset
df = pd.read_csv(INPUT_FILE)

# Get one row per report for splitting
reports = df.drop_duplicates(subset="report_id").copy()

# Split report IDs, preserving class proportions
train_ids, test_ids = train_test_split(
    reports["report_id"],
    test_size=0.20,
    random_state=42,
    stratify=reports["label"]
)

# Assign all images of each report to the same split
train_df = df[df["report_id"].isin(train_ids)].copy()
test_df = df[df["report_id"].isin(test_ids)].copy()

# Save datasets
train_df.to_csv(
    OUTPUT_DIR / "train_dataset.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test_dataset.csv",
    index=False
)

# Verify there is no report overlap
overlap = set(train_df["report_id"]) & set(test_df["report_id"])

print("\n===== DATASET SPLITTING COMPLETED =====")

print("Training reports:", train_df["report_id"].nunique())
print("Testing reports:", test_df["report_id"].nunique())

print("Training image-text pairs:", len(train_df))
print("Testing image-text pairs:", len(test_df))

print("\nTraining labels:")
print(train_df["label_name"].value_counts())

print("\nTesting labels:")
print(test_df["label_name"].value_counts())

print("\nReports appearing in both sets:", len(overlap))

print("\n===== SPLITTING COMPLETED =====")
