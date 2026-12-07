
import pandas as pd
from pathlib import Path
from collections import Counter

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "matched_multimodal_dataset.csv"
)

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

# ==========================================
# 2. FINDING CATEGORIES
# ==========================================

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

# ==========================================
# 3. LOAD DATA
# ==========================================

print("\n===== LABEL ANNOTATION AUDIT =====")

df = pd.read_csv(INPUT_FILE)

print("Total image rows:", len(df))
print("Unique reports:", df["report_id"].nunique())

if "Problems" not in df.columns:
    raise ValueError("Problems column not found.")

reports = df[
    ["report_id", "Problems"]
].drop_duplicates("report_id").copy()

# ==========================================
# 4. EXTRACT ANNOTATIONS
# ==========================================

def get_annotations(value):

    if pd.isna(value):
        return []

    return [
        item.strip().lower()
        for item in str(value).split(";")
        if item.strip()
    ]

reports["annotations"] = reports["Problems"].apply(
    get_annotations
)

# ==========================================
# 5. ASSIGN CURRENT LABEL LOGIC
# ==========================================

def classify_report(annotations):

    if not annotations:
        return "Excluded: empty"

    annotation_set = set(annotations)

    if annotation_set == {"normal"}:
        return "Normal"

    if annotation_set.intersection(PULMONARY_FINDINGS):
        return "Abnormal"

    return "Excluded: unmatched"


reports["audit_category"] = reports["annotations"].apply(
    classify_report
)

print("\n===== REPORT CATEGORY COUNTS =====")

print(
    reports["audit_category"]
    .value_counts()
)

# ==========================================
# 6. ANNOTATION FREQUENCY
# ==========================================

print("\n===== MOST COMMON ANNOTATIONS =====")

all_annotations = Counter(
    item
    for annotations in reports["annotations"]
    for item in set(annotations)
)

for annotation, count in all_annotations.most_common(40):

    print(f"{annotation}: {count}")

# ==========================================
# 7. NORMAL WITH OTHER ANNOTATIONS
# ==========================================

print("\n===== NORMAL MIXED WITH OTHER FINDINGS =====")

mixed_normal = reports[
    reports["annotations"].apply(
        lambda items: "normal" in items and len(set(items)) > 1
    )
]

print("Reports containing normal plus other annotations:",
      len(mixed_normal))

if not mixed_normal.empty:

    print(
        mixed_normal[
            ["report_id", "Problems"]
        ].head(15).to_string(index=False)
    )

# ==========================================
# 8. EXCLUDED REPORTS
# ==========================================

print("\n===== EXCLUDED REPORT SAMPLES =====")

excluded = reports[
    reports["audit_category"].str.startswith("Excluded")
]

print("Total excluded reports:", len(excluded))

if not excluded.empty:

    print(
        excluded[
            ["report_id", "Problems", "audit_category"]
        ].head(20).to_string(index=False)
    )

# ==========================================
# 9. LABEL SUMMARY
# ==========================================

print("\n===== FINAL AUDIT SUMMARY =====")

print("Total unique reports:", len(reports))
print("Normal reports:",
      (reports["audit_category"] == "Normal").sum())
print("Abnormal reports:",
      (reports["audit_category"] == "Abnormal").sum())
print("Excluded reports:", len(excluded))

print("\n===== AUDIT COMPLETED =====")
