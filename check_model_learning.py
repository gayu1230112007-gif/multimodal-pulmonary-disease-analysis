
import pandas as pd
import numpy as np
import tensorflow as tf

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_train_dataset.csv"
)

TEST_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_test_dataset.csv"
)

BEST_MODEL = (
    BASE_DIR / "models" / "best_cnn_model.keras"
)

FINAL_MODEL = (
    BASE_DIR / "models" / "cnn_image_model.keras"
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16


# ==========================================
# 2. LOAD IMAGE
# ==========================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_png(
        image,
        channels=1
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    return image, label


# ==========================================
# 3. CREATE DATASET
# ==========================================

def create_dataset(df):

    paths = df["image_path"].astype(str).values

    labels = df["label"].astype("float32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ==========================================
# 4. CHECK DATASET
# ==========================================

print("\n===== LOADING CANDIDATE DATASETS =====")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("\nTraining images:", len(train_df))
print("Testing images:", len(test_df))

print("\nTraining image-level labels:")
print(train_df["label"].value_counts().sort_index())

print("\nTesting image-level labels:")
print(test_df["label"].value_counts().sort_index())

print("\nTraining report-level labels:")
print(
    train_df.drop_duplicates("report_id")["label"]
    .value_counts()
    .sort_index()
)

print("\nTesting report-level labels:")
print(
    test_df.drop_duplicates("report_id")["label"]
    .value_counts()
    .sort_index()
)


# ==========================================
# 5. PREPARE DATA
# ==========================================

print("\n===== PREPARING IMAGES =====")

train_dataset = create_dataset(train_df)
test_dataset = create_dataset(test_df)


# ==========================================
# 6. CHECK BOTH SAVED MODELS
# ==========================================

models = {
    "BEST MODEL": BEST_MODEL,
    "FINAL MODEL": FINAL_MODEL
}

for model_name, model_path in models.items():

    print("\n================================")
    print(model_name)
    print("================================")

    if not model_path.exists():

        print("Model file not found:", model_path)
        continue

    model = tf.keras.models.load_model(model_path)

    print("\nChecking training predictions...")

    train_probabilities = model.predict(
        train_dataset,
        verbose=1
    ).flatten()

    train_predictions = (
        train_probabilities >= 0.5
    ).astype(int)

    print("\nTraining probability range:")
    print("Minimum:", np.min(train_probabilities))
    print("Maximum:", np.max(train_probabilities))
    print("Mean:", np.mean(train_probabilities))

    print("\nTraining predicted labels:")
    print(
        pd.Series(train_predictions)
        .value_counts()
        .sort_index()
    )

    print("\nChecking testing predictions...")

    test_probabilities = model.predict(
        test_dataset,
        verbose=1
    ).flatten()

    test_predictions = (
        test_probabilities >= 0.5
    ).astype(int)

    print("\nTesting probability range:")
    print("Minimum:", np.min(test_probabilities))
    print("Maximum:", np.max(test_probabilities))
    print("Mean:", np.mean(test_probabilities))

    print("\nTesting predicted labels:")
    print(
        pd.Series(test_predictions)
        .value_counts()
        .sort_index()
    )

print("\n===== MODEL LEARNING CHECK COMPLETED =====")
