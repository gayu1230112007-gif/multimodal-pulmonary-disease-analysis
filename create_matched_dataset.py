
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_FILE = (
    BASE_DIR / "dataset" / "images" / "archive" /
    "indiana_reports.csv"
)

PROJECTION_FILE = (
    BASE_DIR / "dataset" / "images" / "archive" /
    "indiana_projections.csv"
)

IMAGE_DIR = (
    BASE_DIR / "dataset" / "images" / "archive" /
    "images" / "images_normalized"
)

OUTPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matched_multimodal_dataset.csv"
)


def create_dataset():

    print("Loading original metadata...")

    reports = pd.read_csv(REPORT_FILE)
    projections = pd.read_csv(PROJECTION_FILE)

    print("Reports loaded:", len(reports))
    print("Projections loaded:", len(projections))

    # Keep the required clinical information
    reports = reports[
        [
            "uid",
            "MeSH",
            "Problems",
            "indication",
            "findings",
            "impression"
        ]
    ].copy()

    # Match image projections with clinical reports using UID
    merged = projections.merge(
        reports,
        on="uid",
        how="inner",
        validate="many_to_one"
    )

    # Create full image paths
    merged["image_path"] = merged["filename"].apply(
        lambda name: str(IMAGE_DIR / name)
    )

    # Check whether each image actually exists
    merged["image_exists"] = merged["image_path"].apply(
        lambda path: Path(path).is_file()
    )

    # Combine indication and findings as input clinical text.
    # Keep impression separate to avoid accidental label leakage.
    merged["clinical_text"] = (
        merged["indication"].fillna("").astype(str)
        + " "
        + merged["findings"].fillna("").astype(str)
    ).str.strip()

    # Keep only rows with an existing image and non-empty text
    matched = merged[
        merged["image_exists"]
        & (merged["clinical_text"].str.len() > 0)
    ].copy()

    # Rename UID to report_id for clarity
    matched = matched.rename(columns={"uid": "report_id"})

    # Select final columns
    final_columns = [
        "report_id",
        "filename",
        "projection",
        "image_path",
        "clinical_text",
        "indication",
        "findings",
        "impression",
        "MeSH",
        "Problems"
    ]

    matched = matched[final_columns]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    matched.to_csv(OUTPUT_FILE, index=False)

    print("\n===== MATCHING COMPLETED =====")
    print("Total projection records:", len(projections))
    print("Total matched records:", len(merged))
    print("Images found:", int(merged["image_exists"].sum()))
    print("Final image-text pairs:", len(matched))
    print("Unique reports:", matched["report_id"].nunique())
    print("Missing clinical text:", matched["clinical_text"].eq("").sum())

    print("\nFirst 5 matched records:")
    print(
        matched[
            ["report_id", "filename", "projection", "clinical_text"]
        ].head().to_string(index=False)
    )

    print("\nSaved file:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    create_dataset()
