
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILES = [
    "dataset/processed/matching_candidates.csv",
    "dataset/processed/matching_candidates_corrected.csv",
    "dataset/processed/clinical_reports.csv",
    "dataset/processed/clinical_text_structured.csv",
]

for file in FILES:

    path = BASE_DIR / file

    print("\n" + "=" * 60)
    print(file)
    print("=" * 60)

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFirst 2 rows:")
    print(df.head(2).to_string(index=False))