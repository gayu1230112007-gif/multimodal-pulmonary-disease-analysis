
import os
import pandas as pd
import numpy as np

BASE = os.getcwd()
DATA = os.path.join(BASE, "dataset", "processed")

files = {
    "image_train": "image_features_train.csv",
    "text_train": "text_features_train.csv",
    "image_test": "image_features_test.csv",
    "text_test": "text_features_test.csv"
}

dfs = {}

print("\n===== FEATURE ALIGNMENT CHECK =====")

for name, filename in files.items():
    path = os.path.join(DATA, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    dfs[name] = pd.read_csv(path)
    print(name, "shape:", dfs[name].shape)

def check_pair(image_df, text_df, split):
    print(f"\n===== {split} ALIGNMENT =====")

    ids_match = image_df["report_id"].equals(
        text_df["report_id"]
    )

    labels_match = image_df["label"].equals(
        text_df["label"]
    )

    print("Report IDs match:", ids_match)
    print("Labels match:", labels_match)

    if not ids_match:
        raise ValueError(
            f"{split}: Report IDs are not in the same order"
        )

    if not labels_match:
        raise ValueError(
            f"{split}: Labels do not match"
        )

    image_cols = [
        c for c in image_df.columns
        if c.startswith("image_feature_")
    ]

    text_cols = [
        c for c in text_df.columns
        if c.startswith("text_feature_")
    ]

    print("Image feature count:", len(image_cols))
    print("Text feature count:", len(text_cols))

    if len(image_cols) != 64:
        raise ValueError("Expected 64 image features")

    if len(text_cols) != 3000:
        raise ValueError("Expected 3000 text features")

    if image_df[image_cols].isnull().sum().sum() > 0:
        raise ValueError("Missing image feature values")

    if text_df[text_cols].isnull().sum().sum() > 0:
        raise ValueError("Missing text feature values")

    if not np.isfinite(
        image_df[image_cols].to_numpy()
    ).all():
        raise ValueError("Invalid image feature values")

    if not np.isfinite(
        text_df[text_cols].to_numpy()
    ).all():
        raise ValueError("Invalid text feature values")

    print("Alignment and feature checks passed.")

check_pair(
    dfs["image_train"],
    dfs["text_train"],
    "TRAINING"
)

check_pair(
    dfs["image_test"],
    dfs["text_test"],
    "TESTING"
)

print("\n===== ALL ALIGNMENT CHECKS COMPLETED =====")
