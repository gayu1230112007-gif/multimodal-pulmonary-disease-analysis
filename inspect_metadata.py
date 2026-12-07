
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

files = {
    "PROJECTIONS": BASE_DIR / "dataset/images/archive/indiana_projections.csv",
    "REPORTS": BASE_DIR / "dataset/images/archive/indiana_reports.csv",
}

for name, path in files.items():

    print("\n==========", name, "==========")

    df = pd.read_csv(path)

    print("\nTotal rows:", len(df))
    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head(5).to_string(index=False))

    print("\nMissing values:")
    print(df.isnull().sum())
