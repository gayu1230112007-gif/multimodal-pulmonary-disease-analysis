
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_binary_labels.csv"
)

df = pd.read_csv(INPUT_FILE)

print("\n===== INSPECTING CANDIDATE LABELS =====")

# Select one row per report
reports = df.drop_duplicates(
    subset="report_id"
).copy()

for label, name in [(0, "NORMAL"), (1, "ABNORMAL")]:

    print(f"\n========== {name} REPORTS ==========")

    samples = reports[
        reports["label"] == label
    ].head(10)

    for _, row in samples.iterrows():

        print("\n----------------------------------")
        print("Report ID:", row["report_id"])
        print("Label:", row["label"])
        print("Problems:", row.get("Problems", ""))
        print("Findings:", str(row.get("findings", ""))[:500])
        print("Impression:", str(row.get("impression", ""))[:500])
        print("Image:", row.get("filename", ""))

print("\n===== SAMPLE INSPECTION COMPLETED =====")
