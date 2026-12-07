
import pandas as pd
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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

MODEL_FILE = (
    BASE_DIR / "models" /
    "best_cnn_model.keras"
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16


# ==========================================
# 2. CHECK FILES
# ==========================================

print("\n===== CNN PREDICTION CHECK =====")

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_FILE}"
    )

if not TEST_FILE.exists():
    raise FileNotFoundError(
        f"Testing dataset not found: {TEST_FILE}"
    )

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        f"CNN model not found: {MODEL_FILE}"
    )


# ==========================================
# 3. LOAD DATASETS
# ==========================================

print("\n===== LOADING DATASETS =====")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

required_columns = [
    "image_path",
    "report_id",
    "label"
]

for column in required_columns:

    if column not in train_df.columns:
        raise ValueError(
            f"Missing training column: {column}"
        )

    if column not in test_df.columns:
        raise ValueError(
            f"Missing testing column: {column}"
        )

print("Training images:", len(train_df))
print("Testing images:", len(test_df))


# ==========================================
# 4. CHECK LABEL DISTRIBUTION
# ==========================================

print("\n===== TRAIN LABEL DISTRIBUTION =====")

print(
    train_df["label"]
    .value_counts()
    .sort_index()
)

print("\n===== TEST LABEL DISTRIBUTION =====")

print(
    test_df["label"]
    .value_counts()
    .sort_index()
)


# ==========================================
# 5. CHECK REPORT SEPARATION
# ==========================================

train_reports = set(train_df["report_id"])
test_reports = set(test_df["report_id"])

overlap = train_reports.intersection(test_reports)

print("\n===== REPORT OVERLAP CHECK =====")

print("Training reports:", len(train_reports))
print("Testing reports:", len(test_reports))
print("Overlapping reports:", len(overlap))

if overlap:
    raise ValueError(
        "Report leakage detected! Stop evaluation."
    )


# ==========================================
# 6. CHECK IMAGE PATHS
# ==========================================

print("\n===== CHECKING IMAGE PATHS =====")

missing_images = [
    path for path in test_df["image_path"].astype(str)
    if not Path(path).is_file()
]

print("Missing test images:", len(missing_images))

if missing_images:
    raise FileNotFoundError(
        "Some test images are missing. Check image paths."
    )


# ==========================================
# 7. LOAD CNN MODEL
# ==========================================

print("\n===== LOADING CNN MODEL =====")

model = tf.keras.models.load_model(
    MODEL_FILE
)

model.summary()


# ==========================================
# 8. CREATE TEST DATASET
# ==========================================

print("\n===== PREPARING TEST IMAGES =====")


def load_test_image(image_path, label):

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


image_paths = test_df["image_path"].astype(str).values

labels = test_df["label"].astype("float32").values

test_dataset = tf.data.Dataset.from_tensor_slices(
    (image_paths, labels)
)

test_dataset = test_dataset.map(
    load_test_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(BATCH_SIZE)

test_dataset = test_dataset.prefetch(
    tf.data.AUTOTUNE
)

print("Test image pipeline ready.")


# ==========================================
# 9. GENERATE PREDICTIONS
# ==========================================

print("\n===== GENERATING CNN PREDICTIONS =====")

y_true = test_df["label"].astype(int).values

probabilities = model.predict(
    test_dataset,
    verbose=1
).flatten()

y_pred = (
    probabilities >= 0.5
).astype(int)


# ==========================================
# 10. PREDICTION PROBABILITY ANALYSIS
# ==========================================

print("\n===== PREDICTION PROBABILITIES =====")

print("Minimum:", np.min(probabilities))
print("Maximum:", np.max(probabilities))
print("Mean:", np.mean(probabilities))
print("Median:", np.median(probabilities))

print("\nProbability Percentiles:")

print(
    np.percentile(
        probabilities,
        [0, 25, 50, 75, 100]
    )
)


# ==========================================
# 11. PREDICTED LABEL DISTRIBUTION
# ==========================================

print("\n===== PREDICTED LABEL DISTRIBUTION =====")

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
)

print("\nLabel meaning:")

print("0 = Normal")
print("1 = Abnormal")

print("\nClassification threshold: 0.5")


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

print("\n===== CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print(cm)

print("\nConfusion Matrix Meaning:")

print("Top-left  = True Normal")
print("Top-right = Normal predicted as Abnormal")
print("Bottom-left = Abnormal predicted as Normal")
print("Bottom-right = True Abnormal")


# ==========================================
# 13. CLASSIFICATION METRICS
# ==========================================

print("\n===== CLASSIFICATION METRICS =====")

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")


# ==========================================
# 14. DETAILED CLASSIFICATION REPORT
# ==========================================

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Normal",
            "Abnormal"
        ],
        zero_division=0
    )
)


# ==========================================
# 15. SAVE PREDICTIONS
# ==========================================

print("\n===== SAVING PREDICTIONS =====")

results_df = test_df.copy()

results_df["actual_label"] = y_true

results_df["predicted_probability"] = probabilities

results_df["predicted_label"] = y_pred

results_df["prediction_status"] = np.where(
    y_true == y_pred,
    "Correct",
    "Incorrect"
)

OUTPUT_FILE = (
    BASE_DIR / "outputs" /
    "cnn_prediction_results.csv"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Prediction results saved to:")
print(OUTPUT_FILE)


# ==========================================
# 16. FINAL STATUS
# ==========================================

print("\n===== CNN PREDICTION CHECK COMPLETED =====")

print("Total test images:", len(y_true))
print("Correct predictions:", np.sum(y_true == y_pred))
print("Incorrect predictions:", np.sum(y_true != y_pred))

