
import os
import numpy as np
import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer

# ==========================================
# TEXT FEATURE EXTRACTION
# ==========================================

print("\n====================================")
print("CLINICAL TEXT FEATURE EXTRACTION")
print("====================================")

# Project paths
BASE_DIR = os.getcwd()

PROCESSED_DIR = os.path.join(
    BASE_DIR, "dataset", "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# Input files
TEXT_FILE = os.path.join(
    PROCESSED_DIR, "clinical_text_structured.csv"
)

TRAIN_FILE = os.path.join(
    PROCESSED_DIR, "multimodal_train_reports.csv"
)

TEST_FILE = os.path.join(
    PROCESSED_DIR, "multimodal_test_reports.csv"
)

# Output files
TRAIN_OUTPUT = os.path.join(
    PROCESSED_DIR, "text_features_train.csv"
)

TEST_OUTPUT = os.path.join(
    PROCESSED_DIR, "text_features_test.csv"
)

VECTORIZER_OUTPUT = os.path.join(
    MODEL_DIR, "tfidf_vectorizer.pkl"
)


# ==========================================
# LOAD DATA
# ==========================================

print("\n===== LOADING DATA =====")

clinical_df = pd.read_csv(TEXT_FILE)
train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Clinical records:", len(clinical_df))
print("Training reports:", len(train_df))
print("Testing reports:", len(test_df))


# ==========================================
# PREPARE CLINICAL TEXT
# ==========================================

print("\n===== PREPARING CLINICAL TEXT =====")

required_columns = [
    "report_id",
    "indication"
]

for column in required_columns:
    if column not in clinical_df.columns:
        raise ValueError(
            f"Missing column in clinical data: {column}"
        )

# Keep one combined indication text per report.
clinical_df["indication"] = (
    clinical_df["indication"]
    .fillna("")
    .astype(str)
    .str.strip()
)

clinical_df = clinical_df[
    ["report_id", "indication"]
].copy()

# Remove empty text rows
clinical_df = clinical_df[
    clinical_df["indication"] != ""
]

# Combine multiple image records belonging to one report.
clinical_df = (
    clinical_df.groupby("report_id")["indication"]
    .apply(
        lambda texts: " ".join(
            dict.fromkeys(texts)
        )
    )
    .reset_index()
)

print("Unique reports with text:", len(clinical_df))


# ==========================================
# MATCH TRAINING AND TESTING REPORTS
# ==========================================

print("\n===== MATCHING REPORTS =====")

train_df = train_df[
    ["report_id", "label"]
].copy()

test_df = test_df[
    ["report_id", "label"]
].copy()

train_data = train_df.merge(
    clinical_df,
    on="report_id",
    how="left",
    sort=False
)

test_data = test_df.merge(
    clinical_df,
    on="report_id",
    how="left",
    sort=False
)

train_data["indication"] = (
    train_data["indication"].fillna("")
)

test_data["indication"] = (
    test_data["indication"].fillna("")
)

# Keep report order unchanged
train_data = train_data.reset_index(drop=True)
test_data = test_data.reset_index(drop=True)

print("Matched training reports:", len(train_data))
print("Matched testing reports:", len(test_data))

print(
    "Training reports with empty text:",
    (train_data["indication"].str.strip() == "").sum()
)

print(
    "Testing reports with empty text:",
    (test_data["indication"].str.strip() == "").sum()
)


# ==========================================
# TF-IDF FEATURE EXTRACTION
# ==========================================

print("\n===== TF-IDF FEATURE EXTRACTION =====")

vectorizer = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    stop_words="english",
    lowercase=True,
    dtype=np.float32
)

X_train = vectorizer.fit_transform(
    train_data["indication"]
)

X_test = vectorizer.transform(
    test_data["indication"]
)

print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)


# ==========================================
# CONVERT FEATURES TO DATAFRAMES
# ==========================================

print("\n===== SAVING TEXT FEATURES =====")

train_features = pd.DataFrame(
    X_train.toarray(),
    columns=[
        f"text_feature_{i}"
        for i in range(X_train.shape[1])
    ]
)

test_features = pd.DataFrame(
    X_test.toarray(),
    columns=[
        f"text_feature_{i}"
        for i in range(X_test.shape[1])
    ]
)

# Add report ID and label
train_features.insert(
    0, "label", train_data["label"].values
)

train_features.insert(
    0, "report_id", train_data["report_id"].values
)

test_features.insert(
    0, "label", test_data["label"].values
)

test_features.insert(
    0, "report_id", test_data["report_id"].values
)

# Save CSV files
train_features.to_csv(
    TRAIN_OUTPUT,
    index=False
)

test_features.to_csv(
    TEST_OUTPUT,
    index=False
)

# Save fitted vectorizer
with open(VECTORIZER_OUTPUT, "wb") as file:
    pickle.dump(vectorizer, file)


# ==========================================
# FINAL VERIFICATION
# ==========================================

print("\n===== FINAL VERIFICATION =====")

print("Training output:", train_features.shape)
print("Testing output:", test_features.shape)

print(
    "Training missing values:",
    train_features.isnull().sum().sum()
)

print(
    "Testing missing values:",
    test_features.isnull().sum().sum()
)

print("\nSaved files:")
print(TRAIN_OUTPUT)
print(TEST_OUTPUT)
print(VECTORIZER_OUTPUT)

print("\n====================================")
print("TEXT FEATURE EXTRACTION COMPLETED")
print("====================================")
