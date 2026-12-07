
import pandas as pd
import joblib

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TEXT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "clinical_text_structured.csv"
)

LABEL_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_binary_labels.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. TEXT MODEL TRAINING
# ==========================================

def train_text_model():

    print("\n===== CLINICAL TEXT MODEL =====")

    # Load clinical text dataset
    text_df = pd.read_csv(TEXT_FILE)

    # Load binary labels
    label_df = pd.read_csv(LABEL_FILE)

    label_df = label_df[
        ["report_id", "label"]
    ].drop_duplicates("report_id")

    # Merge text and labels
    df = text_df.merge(
        label_df,
        on="report_id",
        how="inner"
    )

    # Use indication only
    df["indication"] = (
        df["indication"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Remove empty text
    df = df[
        df["indication"] != ""
    ].copy()

    # One record per report
    df = df.drop_duplicates(
        subset="report_id"
    ).copy()

    print("Total usable reports:", len(df))

    # Input and target
    X_text = df["indication"]
    y = df["label"].astype(int)
    groups = df["report_id"]

    # ======================================
    # 3. TRAIN / TEST SPLIT
    # ======================================

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            X_text,
            y,
            groups
        )
    )

    X_train_text = X_text.iloc[train_idx]
    X_test_text = X_text.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("Training reports:", len(X_train_text))
    print("Testing reports:", len(X_test_text))

    # ======================================
    # 4. TF-IDF FEATURE EXTRACTION
    # ======================================

    print("\n===== TF-IDF FEATURE EXTRACTION =====")

    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    X_train = vectorizer.fit_transform(
        X_train_text
    )

    X_test = vectorizer.transform(
        X_test_text
    )

    print("Training feature shape:", X_train.shape)
    print("Testing feature shape:", X_test.shape)

    # ======================================
    # 5. RANDOM FOREST CLASSIFIER
    # ======================================

    print("\n===== TRAINING RANDOM FOREST =====")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    # ======================================
    # 6. MODEL PREDICTION
    # ======================================

    predictions = model.predict(
        X_test
    )

    # ======================================
    # 7. MODEL EVALUATION
    # ======================================

    print("\n===== TEXT MODEL RESULTS =====")

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("Accuracy:", accuracy)

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Abnormal"],
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nConfusion Matrix:")
    print(matrix)

    # ======================================
    # 8. SAVE MODEL AND VECTORIZER
    # ======================================

    print("\n===== SAVING TEXT MODEL =====")

    joblib.dump(
        model,
        MODEL_DIR / "text_model.pkl"
    )

    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    print("Saved Random Forest model:")
    print(MODEL_DIR / "text_model.pkl")

    print("Saved TF-IDF vectorizer:")
    print(MODEL_DIR / "tfidf_vectorizer.pkl")

    print("\n===== TEXT MODEL COMPLETED =====")


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    train_text_model()
