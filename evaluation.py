
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

from src.image_model import create_dataset
from src.config import GRAPH_DIR, REPORT_DIR


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "test_dataset.csv"
)

MODEL_FILE = (
    BASE_DIR / "models" / "best_cnn_model.keras"
)


# ==========================================
# 2. EVALUATION FUNCTION
# ==========================================

def evaluate_model(y_true, y_pred):

    print("\n===== CNN MODEL EVALUATION =====")

    # Calculate performance metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    print("\nAccuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Class 0", "Class 1"],
        zero_division=0
    )

    print("\n===== CLASSIFICATION REPORT =====")
    print(report)

    # Save classification report
    with open(
        REPORT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # Confusion matrix
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    print("\n===== CONFUSION MATRIX =====")
    print(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Class 0", "Class 1"]
    )

    display.plot(xticks_rotation=0)

    plt.title("CNN Pulmonary Classification")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "confusion_matrix.png"
    )

    plt.close()

    print("\nEvaluation files saved successfully.")


# ==========================================
# 3. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\n===== LOADING TEST DATA =====")

    test_df = pd.read_csv(TEST_FILE)

    print("Total test images:", len(test_df))

    print("\n===== CREATING TEST DATASET =====")

    test_dataset = create_dataset(test_df)

    print("\n===== LOADING TRAINED CNN MODEL =====")

    model = tf.keras.models.load_model(
        MODEL_FILE
    )

    print("\n===== GENERATING CNN PREDICTIONS =====")

    probabilities = model.predict(
        test_dataset,
        verbose=1
    ).flatten()

    # Actual labels
    y_true = test_df["label"].astype(int).values

    # Predicted labels
    y_pred = (
        probabilities >= 0.5
    ).astype(int)

    # Check prediction and label counts
    if len(y_true) != len(y_pred):
        raise ValueError(
            "Prediction count does not match actual label count."
        )

    print("\nActual label count:", len(y_true))
    print("Predicted label count:", len(y_pred))

    print("\n===== PREDICTED LABEL DISTRIBUTION =====")

    print(
        pd.Series(y_pred).value_counts().sort_index()
    )

    # Run evaluation
    evaluate_model(y_true, y_pred)

    print("\n===== CNN EVALUATION COMPLETED =====")
