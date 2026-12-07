
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "processed"

TRAIN_FILE = DATA_DIR / "candidate_train_dataset.csv"
TEST_FILE = DATA_DIR / "candidate_test_dataset.csv"
TEXT_FILE = DATA_DIR / "clinical_text_structured.csv"

OUTPUT_TRAIN = DATA_DIR / "multimodal_train_reports.csv"
OUTPUT_TEST = DATA_DIR / "multimodal_test_reports.csv"


def prepare_report_data(image_df, clinical_df):

    # Keep only reports with usable clinical indications
    clinical_df["indication"] = (
        clinical_df["indication"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    clinical_df = clinical_df[
        clinical_df["indication"] != ""
    ].copy()

    # Check for conflicting indications within reports
    conflicts = (
        clinical_df.groupby("report_id")["indication"]
        .nunique()
    )

    if (conflicts > 1).any():
        raise ValueError(
            "Some reports have conflicting indications. "
            "Inspect them before continuing."
        )

    # One clinical record per report
    clinical_reports = (
        clinical_df[
            ["report_id", "indication"]
        ]
        .drop_duplicates("report_id")
    )

    # Verify image labels are consistent within each report
    label_counts = image_df.groupby("report_id")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError("Conflicting image labels found.")

    # One record per report, preserving all its image paths
    image_reports = (
        image_df.groupby("report_id")
        .agg(
            label=("label", "first"),
            image_paths=("image_path", lambda x: "||".join(
                x.astype(str).tolist()
            ))
        )
        .reset_index()
    )

    # Match image and clinical data
    merged = image_reports.merge(
        clinical_reports,
        on="report_id",
        how="inner",
        validate="one_to_one"
    )

    return merged


if __name__ == "__main__":

    print("\n===== CREATING MULTIMODAL DATASET =====")

    train_images = pd.read_csv(TRAIN_FILE)
    test_images = pd.read_csv(TEST_FILE)
    clinical = pd.read_csv(TEXT_FILE)

    train_reports = prepare_report_data(
        train_images.copy(),
        clinical.copy()
    )

    test_reports = prepare_report_data(
        test_images.copy(),
        clinical.copy()
    )

    # Check report-level separation
    train_ids = set(train_reports["report_id"])
    test_ids = set(test_reports["report_id"])

    overlap = train_ids & test_ids

    if overlap:
        raise ValueError("Training/testing report overlap detected.")

    train_reports.to_csv(OUTPUT_TRAIN, index=False)
    test_reports.to_csv(OUTPUT_TEST, index=False)

    print("\nTraining reports:", len(train_reports))
    print("Testing reports:", len(test_reports))

    print("\nTraining labels:")
    print(train_reports["label"].value_counts().sort_index())

    print("\nTesting labels:")
    print(test_reports["label"].value_counts().sort_index())

    print("\nTraining-testing overlap:", len(overlap))

    print("\nSaved:")
    print(OUTPUT_TRAIN)
    print(OUTPUT_TEST)

    print("\n===== MULTIMODAL DATASET COMPLETED =====")
