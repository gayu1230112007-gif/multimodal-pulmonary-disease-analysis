
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matched_multimodal_dataset.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_binary_labels.csv"
)

PULMONARY_FINDINGS = {
    "calcified granuloma",
    "granuloma",
    "pulmonary atelectasis",
    "pleural effusion",
    "emphysema",
    "pulmonary disease, chronic obstructive",
    "pulmonary fibrosis",
    "airspace disease",
    "pneumonia",
    "consolidation",
    "pneumothorax",
    "pulmonary edema",
    "pulmonary congestion",
    "infiltrate",
    "opacity",
    "nodule",
    "mass",
    "bronchiectasis",
    "pleural thickening",
    "interstitial lung disease"
}

print("\n===== CREATING IMAGE-LEVEL CANDIDATE DATASET =====")

df = pd.read_csv(INPUT_FILE)

# Create one label per report
reports = df[["report_id", "Problems"]].drop_duplicates(
    subset="report_id"
).copy()

def assign_label(problems):

    if pd.isna(problems):
        return None

    annotations = {
        item.strip().lower()
        for item in str(problems).split(";")
        if item.strip()
    }

    if annotations == {"normal"}:
        return 0

    if annotations.intersection(PULMONARY_FINDINGS):
        return 1

    return None

reports["label"] = reports["Problems"].apply(assign_label)

# Keep only report IDs with candidate labels
label_map = reports.dropna(subset=["label"])[
    ["report_id", "label"]
].copy()

label_map["label"] = label_map["label"].astype(int)

# Attach each report's label to ALL its matched image rows
labelled_images = df.merge(
    label_map,
    on="report_id",
    how="inner"
)

labelled_images.to_csv(OUTPUT_FILE, index=False)

print("\nUnique labelled reports:", len(label_map))
print("Total labelled image rows:", len(labelled_images))

print("\nReport-level label distribution:")
print(label_map["label"].value_counts().sort_index())

print("\nImage-level label distribution:")
print(labelled_images["label"].value_counts().sort_index())

print("\nImages per report:")
print(labelled_images.groupby("report_id").size().value_counts().sort_index())

print("\nSaved file:")
print(OUTPUT_FILE)

print("\n===== COMPLETED =====")
