
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_binary_labels.csv"
)

TRAIN_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_train_dataset.csv"
)

TEST_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_test_dataset.csv"
)

print("\n===== SPLITTING CANDIDATE DATASET =====")

df = pd.read_csv(INPUT_FILE)

# Split by report ID, keeping each report's images together
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(
        df,
        y=df["label"],
        groups=df["report_id"]
    )
)

train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()

# Verify there is no report overlap
train_reports = set(train_df["report_id"])
test_reports = set(test_df["report_id"])

overlap = train_reports.intersection(test_reports)

print("\nTraining images:", len(train_df))
print("Testing images:", len(test_df))

print("\nTraining reports:", len(train_reports))
print("Testing reports:", len(test_reports))

print("\nReport overlap:", len(overlap))

print("\nTraining label distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nTesting label distribution:")
print(test_df["label"].value_counts().sort_index())

# Save new datasets
train_df.to_csv(TRAIN_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

print("\nTraining file:", TRAIN_FILE)
print("Testing file:", TEST_FILE)

print("\n===== SPLITTING COMPLETED =====")
