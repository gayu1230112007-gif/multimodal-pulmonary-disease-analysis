
from pathlib import Path
import pandas as pd
import shutil

# Project locations
processed_folder = Path("dataset/processed")

old_path = (
    r"C:\Users\Dell\OneDrive\Documents\multimodal_pulmonary_ai"
)

new_path = str(Path.cwd())

total_updated = 0

print("Old path:", old_path)
print("New path:", new_path)
print("\nStarting CSV path correction...\n")

for file in processed_folder.glob("*.csv"):

    if "before_path_fix" in file.stem:
        continue

    if "_path_backup" in file.stem:
        continue

    try:
        df = pd.read_csv(file, low_memory=False)
        changed = 0

        for column in df.select_dtypes(include="object").columns:

            count = sum(
                value.count(old_path)
                for value in df[column]
                if isinstance(value, str)
            )

            if count > 0:
                df[column] = df[column].apply(
                    lambda value: (
                        value.replace(old_path, new_path)
                        if isinstance(value, str)
                        else value
                    )
                )
                changed += count

        if changed > 0:

            backup = file.with_name(
                file.stem + "_path_backup.csv"
            )

            shutil.copy2(file, backup)
            df.to_csv(file, index=False)

            print(f"{file.name}: {changed} paths updated")
            print(f"Backup: {backup.name}")

            total_updated += changed

    except Exception as error:
        print(f"Error in {file.name}: {error}")

print("\n================================")
print("PATH CORRECTION COMPLETED")
print("TOTAL PATHS UPDATED:", total_updated)
print("================================")
