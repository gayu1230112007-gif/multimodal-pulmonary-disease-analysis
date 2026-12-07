
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

files = {
    "TRAIN": BASE_DIR / "dataset/processed/image_features_train.csv",
    "TEST": BASE_DIR / "dataset/processed/image_features_test.csv"
}

for name, path in files.items():

    print("\n===================================")
    print(name, "FEATURE CHECK")
    print("===================================")

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("Columns:", len(df.columns))

    print("Missing values:", df.isnull().sum().sum())

    feature_columns = [
        col for col in df.columns
        if col.startswith("image_feature_")
    ]

    features = df[feature_columns].to_numpy()

    print("Feature count:", len(feature_columns))
    print("Infinite values:", np.isinf(features).sum())
    print("Unique report IDs:", df["report_id"].nunique())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

print("\nFEATURE VERIFICATION COMPLETED")
