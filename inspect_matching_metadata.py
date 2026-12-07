
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "images" / "archive"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

files = [
    DATA_DIR / "indiana_reports.csv",
    DATA_DIR / "indiana_projections.csv",
    PROCESSED_DIR / "matching_candidates.csv",
    PROCESSED_DIR / "matching_candidates_corrected.csv"
]

for file in files:
    print("\n" + "=" * 60)
    print("FILE:", file.name)
    print("=" * 60)

    if not file.exists():
        print("File not found!")
        continue

    df = pd.read_csv(file)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
