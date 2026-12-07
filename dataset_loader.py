import pandas as pd

from src.config import CSV_PATH, IMAGE_DIR

REQUIRED_COLUMNS = [
    "image_name",
    "clinical_text",
    "label"
]

def load_dataset():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV file not found: {CSV_PATH}"
        )

    df = pd.read_csv(CSV_PATH)

    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    df = df.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    df["image_path"] = df["image_name"].apply(
        lambda name: str(IMAGE_DIR / str(name))
    )

    df["clinical_text"] = (
        df["clinical_text"].astype(str)
    )

    df["label"] = df["label"].astype(str)

    df = df[
        df["image_path"].apply(
            lambda path: __import__("os").path.isfile(path)
        )
    ].reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid image records found."
        )

    print("Dataset loaded successfully!")
    print("Total records:", len(df))
    print("\nDisease classes:")
    print(df["label"].value_counts())

    return df