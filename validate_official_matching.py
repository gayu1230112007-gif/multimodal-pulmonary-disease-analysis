
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

ARCHIVE = BASE_DIR / "dataset" / "images" / "archive"
PROCESSED = BASE_DIR / "dataset" / "processed"

MATCH_FILE = PROCESSED / "matching_candidates_corrected.csv"
PROJECTION_FILE = ARCHIVE / "indiana_projections.csv"
REPORT_FILE = ARCHIVE / "indiana_reports.csv"


def normalize_id(value):
    name = Path(str(value).replace("\\", "/")).name
    name = name.lower().strip()

    for extension in [".png", ".jpg", ".jpeg", ".dcm"]:
        if name.endswith(extension):
            name = name[:-len(extension)]

    if name.startswith("cxr"):
        name = name[3:]

    return name


def main():

    matched = pd.read_csv(MATCH_FILE, dtype=str)
    projections = pd.read_csv(PROJECTION_FILE, dtype=str)
    reports = pd.read_csv(REPORT_FILE, dtype=str)

    matched["image_key"] = matched["image_id"].apply(normalize_id)
    projections["image_key"] = projections["filename"].apply(normalize_id)

    official = projections[["image_key", "uid"]].drop_duplicates()

    checked = matched.merge(
        official,
        on="image_key",
        how="left",
        suffixes=("_matched", "_official")
    )

    found = checked["uid"].notna()

    correct = (
        checked["report_id"].str.strip()
        == checked["uid"].str.strip()
    )

    report_ids = set(reports["uid"].dropna().str.strip())
    report_exists = checked["report_id"].str.strip().isin(report_ids)

    print("\n===== OFFICIAL MATCHING VALIDATION =====")
    print("Total matching rows:", len(checked))
    print("Images found in official metadata:", found.sum())
    print("Images missing from official metadata:", (~found).sum())
    print("Report IDs matching official image UID:", (found & correct).sum())
    print("Report ID mismatches:", (found & ~correct).sum())
    print("Report IDs present in reports CSV:", report_exists.sum())

    
    # Inspect unmatched records
    missing = checked[~found]

    print("\n===== FIRST 20 UNMATCHED RECORDS =====")

    print(
        missing[
            ["report_id", "image_id", "image_path"]
        ].head(20).to_string(index=False)
    )

    print("\n===== FIRST 20 OFFICIAL IMAGE FILENAMES =====")

    print(
        projections["filename"].head(20).to_string(index=False)
    )

    print("\n===== VALIDATION COMPLETED =====")


if __name__ == "__main__":
    main()
