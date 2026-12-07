
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from scipy.sparse import hstack, csr_matrix


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_REPORTS = DATA_DIR / "multimodal_train_reports.csv"
TEST_REPORTS = DATA_DIR / "multimodal_test_reports.csv"

TRAIN_IMAGE_FEATURES = DATA_DIR / "image_features_train.csv"
TEST_IMAGE_FEATURES = DATA_DIR / "image_features_test.csv"


# ==========================================
# 2. LOAD DATASETS
# ==========================================

def load_datasets():

    print("\n===== LOADING MULTIMODAL DATASETS =====")

    required_files = [
        TRAIN_REPORTS,
        TEST_REPORTS,
        TRAIN_IMAGE_FEATURES,
        TEST_IMAGE_FEATURES
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    train_reports = pd.read_csv(
        TRAIN_REPORTS,
        dtype={"report_id": str}
    )

    test_reports = pd.read_csv(
        TEST_REPORTS,
        dtype={"report_id": str}
    )

    train_images = pd.read_csv(
        TRAIN_IMAGE_FEATURES,
        dtype={"report_id": str}
    )

    test_images = pd.read_csv(
        TEST_IMAGE_FEATURES,
        dtype={"report_id": str}
    )

    print("Training reports:", len(train_reports))
    print("Testing reports:", len(test_reports))

    return (
        train_reports,
        test_reports,
        train_images,
        test_images
    )


# ==========================================
# 3. MERGE IMAGE AND TEXT DATA
# ==========================================

def merge_datasets(
    reports,
    image_features,
    dataset_name
):

    print(f"\n===== MERGING {dataset_name} DATA =====")

    if reports["report_id"].duplicated().any():
        raise ValueError(
            f"Duplicate report IDs in {dataset_name} reports"
        )

    if image_features["report_id"].duplicated().any():
        raise ValueError(
            f"Duplicate report IDs in {dataset_name} image features"
        )

    merged = reports.merge(
        image_features,
        on="report_id",
        how="inner",
        suffixes=("_report", "_image"),
        validate="one_to_one"
    )

    if len(merged) != len(reports):
        raise ValueError(
            f"Some {dataset_name} reports have no image features"
        )

    if not (
        merged["label_report"].to_numpy()
        == merged["label_image"].to_numpy()
    ).all():

        raise ValueError(
            f"Label mismatch in {dataset_name} dataset"
        )

    merged["label"] = merged["label_report"].astype(int)

    if merged["indication"].isna().any():
        raise ValueError(
            f"Missing clinical text in {dataset_name} dataset"
        )

    if (merged["indication"].astype(str).str.strip() == "").any():
        raise ValueError(
            f"Empty clinical text in {dataset_name} dataset"
        )

    print("Merged reports:", len(merged))
    print("Merge successful.")

    return merged


# ==========================================
# 4. PREPARE IMAGE FEATURES
# ==========================================

def prepare_image_features(train_data, test_data):

    print("\n===== PREPARING IMAGE FEATURES =====")

    feature_columns = sorted(
        [
            column
            for column in train_data.columns
            if column.startswith("image_feature_")
        ],
        key=lambda name: int(name.split("_")[-1])
    )

    if len(feature_columns) != 64:
        raise ValueError(
            f"Expected 64 image features, found {len(feature_columns)}"
        )

    if not all(
        column in test_data.columns
        for column in feature_columns
    ):
        raise ValueError(
            "Training and testing image feature columns do not match"
        )

    X_train_image = train_data[
        feature_columns
    ].to_numpy(dtype=np.float32)

    X_test_image = test_data[
        feature_columns
    ].to_numpy(dtype=np.float32)

    if not np.isfinite(X_train_image).all():
        raise ValueError("Invalid values in training image features")

    if not np.isfinite(X_test_image).all():
        raise ValueError("Invalid values in testing image features")

    print("Training image shape:", X_train_image.shape)
    print("Testing image shape:", X_test_image.shape)

    return X_train_image, X_test_image


# ==========================================
# 5. EXTRACT CLINICAL TEXT FEATURES
# ==========================================

def prepare_text_features(train_data, test_data):

    print("\n===== PREPARING CLINICAL TEXT FEATURES =====")

    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    # Learn vocabulary only from training text
    X_train_text = vectorizer.fit_transform(
        train_data["indication"].astype(str)
    )

    # Use the same vocabulary for testing text
    X_test_text = vectorizer.transform(
        test_data["indication"].astype(str)
    )

    print("Training text shape:", X_train_text.shape)
    print("Testing text shape:", X_test_text.shape)

    joblib.dump(
        vectorizer,
        MODEL_DIR / "fusion_tfidf_vectorizer.pkl"
    )

    return X_train_text, X_test_text


# ==========================================
# 6. CREATE CLASSIFIER
# ==========================================

def create_classifier():

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return model


# ==========================================
# 7. EVALUATE MODEL
# ==========================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name
):

    print("\n===================================")
    print(f"{model_name} EVALUATION")
    print("===================================")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Abnormal"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# ==========================================
# 8. MAIN MULTIMODAL TRAINING
# ==========================================

def main():

    print("\n===================================")
    print("MULTIMODAL PULMONARY DISEASE MODEL")
    print("===================================")

    # Load datasets
    (
        train_reports,
        test_reports,
        train_images,
        test_images
    ) = load_datasets()

    # Merge image features with report text
    train_data = merge_datasets(
        train_reports,
        train_images,
        "TRAINING"
    )

    test_data = merge_datasets(
        test_reports,
        test_images,
        "TESTING"
    )

    # Check train/test report separation
    overlap = set(
        train_data["report_id"]
    ).intersection(
        set(test_data["report_id"])
    )

    if overlap:
        raise ValueError(
            "Training and testing reports overlap!"
        )

    print("\nNo training-testing report overlap.")

    # Prepare labels
    y_train = train_data["label"].to_numpy()
    y_test = test_data["label"].to_numpy()

    # Prepare image features
    X_train_image, X_test_image = prepare_image_features(
        train_data,
        test_data
    )

    # Prepare text features
    X_train_text, X_test_text = prepare_text_features(
        train_data,
        test_data
    )

    # ======================================
    # IMAGE-ONLY MODEL
    # ======================================

    print("\n===== TRAINING IMAGE-ONLY MODEL =====")

    image_model = create_classifier()

    image_model.fit(
        X_train_image,
        y_train
    )

    image_results = evaluate_model(
        image_model,
        X_test_image,
        y_test,
        "IMAGE-ONLY MODEL"
    )

    joblib.dump(
        image_model,
        MODEL_DIR / "image_feature_classifier.pkl"
    )

    # ======================================
    # TEXT-ONLY MODEL
    # ======================================

    print("\n===== TRAINING TEXT-ONLY MODEL =====")

    text_model = create_classifier()

    text_model.fit(
        X_train_text,
        y_train
    )

    text_results = evaluate_model(
        text_model,
        X_test_text,
        y_test,
        "TEXT-ONLY MODEL"
    )

    joblib.dump(
        text_model,
        MODEL_DIR / "fusion_text_classifier.pkl"
    )

    # ======================================
    # FEATURE FUSION
    # ======================================

    print("\n===== COMBINING IMAGE AND TEXT FEATURES =====")

    X_train_fusion = hstack(
        [
            X_train_text,
            csr_matrix(X_train_image)
        ],
        format="csr"
    )

    X_test_fusion = hstack(
        [
            X_test_text,
            csr_matrix(X_test_image)
        ],
        format="csr"
    )

    print(
        "Combined training shape:",
        X_train_fusion.shape
    )

    print(
        "Combined testing shape:",
        X_test_fusion.shape
    )

    # ======================================
    # TRAIN FUSION CLASSIFIER
    # ======================================

    print("\n===== TRAINING MULTIMODAL FUSION MODEL =====")

    fusion_model = create_classifier()

    fusion_model.fit(
        X_train_fusion,
        y_train
    )

    # ======================================
    # FUSION MODEL EVALUATION
    # ======================================

    fusion_results = evaluate_model(
        fusion_model,
        X_test_fusion,
        y_test,
        "MULTIMODAL FUSION MODEL"
    )

    # Save fusion classifier
    joblib.dump(
        fusion_model,
        MODEL_DIR / "multimodal_fusion_model.pkl"
    )

    # ======================================
    # COMPARE ALL THREE MODELS
    # ======================================

    print("\n===================================")
    print("FINAL MODEL COMPARISON")
    print("===================================")

    comparison = pd.DataFrame(
        [
            image_results,
            text_results,
            fusion_results
        ]
    )

    print(
        comparison.to_string(index=False)
    )

    comparison.to_csv(
        DATA_DIR / "model_comparison.csv",
        index=False
    )

    print("\nModel comparison saved.")

    print("\n===================================")
    print("MULTIMODAL MODEL TRAINING COMPLETED")
    print("===================================")


# ==========================================
# 9. RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
