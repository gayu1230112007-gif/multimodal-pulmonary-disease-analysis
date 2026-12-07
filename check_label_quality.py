
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_train_dataset.csv"
)

TEST_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_test_dataset.csv"
)

train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)

print("\n===== DATASET LABEL CHECK =====")

for name, df in [("TRAIN", train), ("TEST", test)]:

    print(f"\n===== {name} DATASET =====")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nLabel counts:")
    print(df["label"].value_counts().sort_index())

    print("\nSample records:")
    print(df[["report_id", "image_path", "label"]].head(10))

    print("\nMissing labels:")
    print(df["label"].isna().sum())

    print("\nUnique labels:")
    print(sorted(df["label"].dropna().unique()))

    print("\nReports with conflicting labels:")
    conflicts = (
        df.groupby("report_id")["label"]
        .nunique()
    )

    print((conflicts > 1).sum())

print("\n===== CHECK COMPLETED =====")
