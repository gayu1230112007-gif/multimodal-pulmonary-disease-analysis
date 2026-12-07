
import re
import pandas as pd
from pathlib import Path
from src.config import BASE_DIR

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matching_candidates_corrected.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "clinical_text_cleaned.csv"
)


def clean_text(text):

    if pd.isna(text):
        return ""

    # Convert text to lowercase
    text = str(text).lower()

    # Remove unnecessary special characters
    text = re.sub(r"[^a-z0-9\s.,/-]", " ", text)

    # Remove extra spaces and line breaks
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_clinical_text():

    print("\n===== CLINICAL TEXT PREPROCESSING =====")

    df = pd.read_csv(INPUT_FILE)

    print("Total records:", len(df))

    # Clean clinical report text
    df["cleaned_text"] = df["clinical_text"].apply(clean_text)

    # Count empty reports
    empty_count = (df["cleaned_text"].str.len() == 0).sum()

    print("Successfully processed:", len(df) - empty_count)
    print("Empty clinical texts:", empty_count)

    # Save processed data
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved cleaned reports to:")
    print(OUTPUT_FILE)

    print("\n===== SAMPLE CLEANED TEXT =====")

    if not df.empty:
        print(df.iloc[0]["cleaned_text"][:500])

    print("\n===== TEXT PREPROCESSING COMPLETED =====")


if __name__ == "__main__":
    preprocess_clinical_text()
