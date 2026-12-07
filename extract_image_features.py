
import pandas as pd
import numpy as np
import tensorflow as tf

from pathlib import Path
from tqdm import tqdm


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_CSV = BASE_DIR / "dataset" / "processed" / "multimodal_train_reports.csv"
TEST_CSV = BASE_DIR / "dataset" / "processed" / "multimodal_test_reports.csv"

MODEL_PATH = BASE_DIR / "models" / "best_cnn_model.keras"

OUTPUT_TRAIN = BASE_DIR / "dataset" / "processed" / "image_features_train.csv"
OUTPUT_TEST = BASE_DIR / "dataset" / "processed" / "image_features_test.csv"

IMAGE_SIZE = (224, 224)


# ==========================================
# 2. LOAD CNN MODEL
# ==========================================

def load_cnn_model():

    print("\n===================================")
    print("LOADING TRAINED CNN")
    print("===================================")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"CNN model not found: {MODEL_PATH}"
        )

    cnn_model = tf.keras.models.load_model(MODEL_PATH)

    print("CNN loaded successfully")
    print("Input shape:", cnn_model.input_shape)
    print("Output shape:", cnn_model.output_shape)

    channels = cnn_model.input_shape[-1]

    if channels not in (1, 3):
        raise ValueError(
            f"Unsupported CNN input channels: {channels}"
        )

    if len(cnn_model.layers) < 2:
        raise ValueError("CNN has no suitable feature layer.")

    feature_layer = cnn_model.layers[-2]

    feature_model = tf.keras.Model(
        inputs=cnn_model.inputs,
        outputs=feature_layer.output
    )

    print("Feature layer:", feature_layer.name)
    print("Feature shape:", feature_model.output_shape)

    return feature_model, channels


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path, channels):

    color_mode = "grayscale" if channels == 1 else "rgb"

    image = tf.keras.utils.load_img(
        str(image_path),
        target_size=IMAGE_SIZE,
        color_mode=color_mode
    )

    image = tf.keras.utils.img_to_array(image)

    image = image.astype("float32") / 255.0

    return np.expand_dims(image, axis=0)


# ==========================================
# 4. EXTRACT FEATURES FROM ONE REPORT
# ==========================================

def extract_report_features(feature_model, channels, image_paths):

    image_features = []

    paths = str(image_paths).split("||")

    for path in paths:

        path = path.strip()

        if not path:
            continue

        image_path = Path(path)

        if not image_path.exists():
            continue

        image = preprocess_image(image_path, channels)

        feature = feature_model.predict(
            image,
            verbose=0
        )

        feature = feature.flatten()

        if np.all(np.isfinite(feature)):
            image_features.append(feature)

    if not image_features:
        return None

    # Average features when a report has multiple images
    report_feature = np.mean(
        np.array(image_features),
        axis=0
    )

    return report_feature


# ==========================================
# 5. PROCESS TRAIN / TEST CSV
# ==========================================

def extract_features(feature_model, channels, csv_path, output_path):

    print("\n===================================")
    print("PROCESSING:", csv_path.name)
    print("===================================")

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    required_columns = [
        "report_id",
        "label",
        "image_paths"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    features = []
    report_ids = []
    labels = []

    skipped_reports = 0

    for _, row in tqdm(df.iterrows(), total=len(df)):

        try:

            feature = extract_report_features(
                feature_model,
                channels,
                row["image_paths"]
            )

            if feature is None:
                skipped_reports += 1
                continue

            features.append(feature)

            report_ids.append(row["report_id"])
            labels.append(row["label"])

        except Exception as error:

            skipped_reports += 1

            print("\nReport processing error:")
            print("Report ID:", row["report_id"])
            print(error)

    if not features:

        raise ValueError(
            "No image features extracted. Check image paths."
        )

    feature_array = np.array(
        features,
        dtype=np.float32
    )

    feature_columns = [
        f"image_feature_{i}"
        for i in range(feature_array.shape[1])
    ]

    feature_df = pd.DataFrame(
        feature_array,
        columns=feature_columns
    )

    feature_df.insert(0, "report_id", report_ids)
    feature_df.insert(1, "label", labels)

    feature_df.to_csv(
        output_path,
        index=False
    )

    print("\n===================================")
    print("FEATURE EXTRACTION RESULTS")
    print("===================================")

    print("Total reports:", len(df))
    print("Successfully processed:", len(feature_df))
    print("Skipped reports:", skipped_reports)

    print("Feature matrix shape:", feature_array.shape)

    print("Feature mean:", float(feature_array.mean()))
    print("Feature standard deviation:", float(feature_array.std()))

    print("\nSaved file:")
    print(output_path)


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    print("\n===================================")
    print("CNN IMAGE FEATURE EXTRACTION")
    print("===================================")

    feature_model, channels = load_cnn_model()

    extract_features(
        feature_model,
        channels,
        TRAIN_CSV,
        OUTPUT_TRAIN
    )

    extract_features(
        feature_model,
        channels,
        TEST_CSV,
        OUTPUT_TEST
    )

    print("\n===================================")
    print("IMAGE FEATURE EXTRACTION COMPLETED")
    print("===================================")


# ==========================================
# 7. RUN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
