
import re
import pandas as pd
from pathlib import Path
from collections import defaultdict
from src.config import BASE_DIR

IMAGE_DIR = (
    BASE_DIR / "dataset" / "images" /
    "archive" / "images" / "images_normalized"
)

REPORT_CSV = (
    BASE_DIR / "dataset" / "processed" /
    "clinical_reports.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"


def get_full_image_id(filename):

    match = re.search(
        r"(?:CXR)?(\d+)_((?:IM)-\d+-\d+)",
        filename,
        re.IGNORECASE
    )

    if match:
        return (
            match.group(1) + "_" +
            match.group(2).upper()
        )

    return None


def match_images_and_reports():

    print("\n===== CORRECTED IMAGE REPORT MATCHING =====")

    reports = pd.read_csv(REPORT_CSV)

    image_paths = [
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]

    print("Total reports:", len(reports))
    print("Total images:", len(image_paths))

    image_index = defaultdict(list)

    for image_path in image_paths:

        image_id = get_full_image_id(image_path.name)

        if image_id:
            image_index[image_id].append(image_path)

    matched_records = []
    unmatched_references = []

    for _, report in reports.iterrows():

        references = report.get("image_references", "")

        if pd.isna(references):
            continue

        for reference in str(references).split(";"):

            reference = reference.strip()

            if not reference:
                continue

            image_id = get_full_image_id(
                Path(reference).name
            )

            if not image_id:
                unmatched_references.append(reference)
                continue

            candidates = image_index.get(image_id, [])

            if candidates:

                for image_path in candidates:

                    matched_records.append({
                        "report_id": report["report_id"],
                        "image_id": image_id,
                        "image_path": str(image_path),
                        "clinical_text": report["clinical_text"]
                    })

            else:
                unmatched_references.append(reference)

    result = pd.DataFrame(matched_records)

    if not result.empty:
        result = result.drop_duplicates(
            subset=["report_id", "image_path"]
        )

    output_file = OUTPUT_DIR / "matching_candidates_corrected.csv"

    result.to_csv(output_file, index=False)

    print("\n===== CORRECTED MATCHING RESULTS =====")

    print("Matched image-report pairs:", len(result))

    print(
        "Reports with matches:",
        result["report_id"].nunique()
        if not result.empty else 0
    )

    print(
        "Unique image files matched:",
        result["image_path"].nunique()
        if not result.empty else 0
    )

    print("Unmatched references:", len(unmatched_references))

    print("\nSaved to:", output_file)

    print("\n===== COMPLETED =====")


if __name__ == "__main__":
    match_images_and_reports()
