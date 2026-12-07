
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# MULTIMODAL CLASSIFIER TRAINING
# ==========================================

print("\n========================================")
print("FINAL MULTIMODAL DISEASE CLASSIFIER")
print("========================================")

BASE_DIR = os.getcwd()

DATA_DIR = os.path.join(
    BASE_DIR, "dataset", "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "models"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "reports"
)

GRAPH_DIR = os.path.join(
    BASE_DIR, "outputs", "graphs"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

# ==========================================
# FILE PATHS
# ==========================================

TRAIN_FILE = os.path.join(
    DATA_DIR, "multimodal_features_train.csv"
)

TEST_FILE = os.path.join(
    DATA_DIR, "multimodal_features_test.csv"
)

MODEL_FILE = os.path.join(
    MODEL_DIR, "multimodal_classifier.pkl"
)

RESULT_FILE = os.path.join(
    OUTPUT_DIR, "multimodal_classification_report.txt"
)

GRAPH_FILE = os.path.join(
    GRAPH_DIR, "multimodal_confusion_matrix.png"
)


# ==========================================
# LOAD DATA
# ==========================================

print("\n===== LOADING FUSED DATASETS =====")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)


# ==========================================
# VALIDATE DATA
# ==========================================

print("\n===== VALIDATING DATA =====")

if not train_df["report_id"].is_unique:
    raise ValueError("Duplicate training report IDs found")

if not test_df["report_id"].is_unique:
    raise ValueError("Duplicate testing report IDs found")

if set(train_df["report_id"]).intersection(
    set(test_df["report_id"])
):
    raise ValueError("Train/test report leakage detected")

if train_df.isnull().sum().sum() > 0:
    raise ValueError("Missing values in training data")

if test_df.isnull().sum().sum() > 0:
    raise ValueError("Missing values in testing data")

feature_cols = [
    col for col in train_df.columns
    if col.startswith("fused_feature_")
]

test_feature_cols = [
    col for col in test_df.columns
    if col.startswith("fused_feature_")
]

if len(feature_cols) != 3064:
    raise ValueError("Expected 3064 training features")

if feature_cols != test_feature_cols:
    raise ValueError("Training/testing feature columns differ")

print("Data validation successful")
print("Total fused features:", len(feature_cols))


# ==========================================
# PREPARE TRAINING AND TESTING DATA
# ==========================================

print("\n===== PREPARING DATA =====")

X_train = train_df[feature_cols].to_numpy(
    dtype=np.float32
)

X_test = test_df[feature_cols].to_numpy(
    dtype=np.float32
)

y_train = train_df["label"].to_numpy()
y_test = test_df["label"].to_numpy()

if not np.isfinite(X_train).all():
    raise ValueError("Invalid training feature values")

if not np.isfinite(X_test).all():
    raise ValueError("Invalid testing feature values")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("\nTraining label distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTesting label distribution:")
print(pd.Series(y_test).value_counts().sort_index())


# ==========================================
# TRAIN RANDOM FOREST CLASSIFIER
# ==========================================

print("\n===== TRAINING RANDOM FOREST =====")

classifier = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

classifier.fit(X_train, y_train)

print("Classifier training completed")


# ==========================================
# SAVE TRAINED MODEL
# ==========================================

print("\n===== SAVING MODEL =====")

with open(MODEL_FILE, "wb") as file:
    pickle.dump(classifier, file)

print("Model saved:", MODEL_FILE)


# ==========================================
# PREDICTION
# ==========================================

print("\n===== TESTING PREDICTIONS =====")

y_pred = classifier.predict(X_test)

print("Predictions completed")


# ==========================================
# MODEL EVALUATION
# ==========================================

print("\n===== MODEL EVALUATION =====")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    zero_division=0
)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n===== CLASSIFICATION REPORT =====")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Abnormal"],
    zero_division=0
)

print(report)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("\n===== CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Abnormal"]
)

fig, ax = plt.subplots(figsize=(7, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Multimodal Classification Confusion Matrix")
plt.tight_layout()

plt.savefig(
    GRAPH_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Confusion matrix saved:", GRAPH_FILE)


# ==========================================
# SAVE EVALUATION REPORT
# ==========================================

with open(RESULT_FILE, "w", encoding="utf-8") as file:

    file.write("MULTIMODAL PULMONARY DISEASE CLASSIFICATION\n")
    file.write("=" * 50 + "\n\n")

    file.write("Image features: 64\n")
    file.write("Text features: 3000\n")
    file.write("Combined features: 3064\n\n")

    file.write(f"Training reports: {len(y_train)}\n")
    file.write(f"Testing reports: {len(y_test)}\n\n")

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========================================")
print("MULTIMODAL CLASSIFIER COMPLETED")
print("========================================")

print("Training reports:", len(y_train))
print("Testing reports:", len(y_test))
print("Combined features:", X_train.shape[1])

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nSaved model:", MODEL_FILE)
print("Saved report:", RESULT_FILE)
print("Saved graph:", GRAPH_FILE)

print("\n========================================")
