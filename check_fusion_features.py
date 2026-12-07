
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "processed"

files = [
    DATA_DIR / "image_features_train.csv",
    DATA_DIR / "image_features_test.csv"
]

for file in files:

    print("\n================================")
    print("CHECKING:", file.name)
    print("================================")

    df = pd.read_csv(file)

    feature_columns = [
        col for col in df.columns
        if col.startswith("image_feature_")
    ]

    X = df[feature_columns].to_numpy(dtype=float)
    y = df["label"].to_numpy()

    # Check feature variation
    feature_std = np.std(X, axis=0)

    varying_features = np.sum(feature_std > 1e-8)
    constant_features = np.sum(feature_std <= 1e-8)

    print("Total features:", len(feature_columns))
    print("Varying features:", varying_features)
    print("Constant features:", constant_features)

    # Compare feature means for Normal and Abnormal
    normal_mean = X[y == 0].mean(axis=0)
    abnormal_mean = X[y == 1].mean(axis=0)

    difference = np.abs(
        normal_mean - abnormal_mean
    )

    print(
        "Average class mean difference:",
        np.mean(difference)
    )

    print(
        "Maximum class mean difference:",
        np.max(difference)
    )

    print("\nTop 10 features by variation:")

    top_indices = np.argsort(feature_std)[::-1][:10]

    for index in top_indices:
        print(
            feature_columns[index],
            "Standard deviation:",
            feature_std[index]
        )

print("\nFEATURE DIAGNOSTIC COMPLETED")
