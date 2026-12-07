
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

reports_path = BASE_DIR / "dataset/images/archive/indiana_reports.csv"
projections_path = BASE_DIR / "dataset/images/archive/indiana_projections.csv"

reports = pd.read_csv(reports_path)
projections = pd.read_csv(projections_path)

print("\n===== REPORTS =====")
print("Columns:", reports.columns.tolist())
print(reports[["uid", "findings", "impression"]].head(5).to_string(index=False))

print("\n===== PROJECTIONS =====")
print("Columns:", projections.columns.tolist())
print(projections.head(5).to_string(index=False))

print("\n===== UID MATCH CHECK =====")
print("Report UID examples:", reports["uid"].head(10).tolist())
