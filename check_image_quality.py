
import pandas as pd
import numpy as np

from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_train_dataset.csv"
)

df = pd.read_csv(TRAIN_FILE)

print("\n===== X-RAY IMAGE QUALITY CHECK =====")

for label in sorted(df["label"].unique()):

    print(f"\n===== LABEL {label} =====")

    samples = df[df["label"] == label].head(10)

    means = []
    stds = []

    for _, row in samples.iterrows():

        image_path = Path(row["image_path"])

        if not image_path.exists():
            print("MISSING:", image_path)
            continue

        try:
            image = Image.open(image_path).convert("L")
            image = image.resize((224, 224))

            pixels = np.array(image, dtype=np.float32)

            means.append(pixels.mean())
            stds.append(pixels.std())

            print(
                "Image:", image_path.name,
                "| Size:", image.size,
                "| Min:", pixels.min(),
                "| Max:", pixels.max(),
                "| Mean:", round(pixels.mean(), 2),
                "| Std:", round(pixels.std(), 2)
            )

        except Exception as e:
            print("ERROR:", image_path, e)

    if means:
        print("\nSummary:")
        print("Images checked:", len(means))
        print("Average pixel mean:", round(np.mean(means), 2))
        print("Average pixel std:", round(np.mean(stds), 2))

print("\n===== IMAGE QUALITY CHECK COMPLETED =====")
