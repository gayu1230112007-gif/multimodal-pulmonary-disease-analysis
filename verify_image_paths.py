
from pathlib import Path
import pandas as pd

folder = Path("dataset/processed")

old_path = (
    r"C:\Users\Dell\OneDrive\Documents\multimodal_pulmonary_ai"
)

print("===== IMAGE PATH VERIFICATION =====\n")

total_images = 0
total_missing = 0
total_old_paths = 0

for file in folder.glob("*.csv"):

    if "_path_backup" in file.stem:
        continue

    if "before_path_fix" in file.stem:
        continue

    try:
        df = pd.read_csv(file, low_memory=False)

        # Check for remaining OneDrive paths
        for column in df.select_dtypes(include="object").columns:
            total_old_paths += sum(
                value.count(old_path)
                for value in df[column]
                if isinstance(value, str)
            )

        # Verify image paths
        if "image_path" not in df.columns:
            continue

        paths = df["image_path"].dropna().astype(str)

        missing = [
            path for path in paths
            if not Path(path).is_file()
        ]

        total_images += len(paths)
        total_missing += len(missing)

        print(f"\nFile: {file.name}")
        print("Image paths:", len(paths))
        print("Missing images:", len(missing))

        if missing:
            print("First missing path:", missing[0])

    except Exception as error:
        print(f"Error reading {file.name}: {error}")

print("\n===== FINAL SUMMARY =====")
print("Total image paths checked:", total_images)
print("Total missing images:", total_missing)
print("Remaining old OneDrive paths:", total_old_paths)
