
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from pathlib import Path
from src.image_model import create_dataset

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_FILE = BASE_DIR / "dataset" / "processed" / "test_dataset.csv"
MODEL_FILE = BASE_DIR / "models" / "best_cnn_model.keras"

print("\n===== LOADING TEST DATA =====")

test_df = pd.read_csv(TEST_FILE)
test_dataset = create_dataset(test_df)

print("Test images:", len(test_df))

print("\n===== LOADING TRAINED MODEL =====")

model = tf.keras.models.load_model(MODEL_FILE)

print("\n===== EVALUATING MODEL =====")

results = model.evaluate(test_dataset, verbose=1)

print("\nTest Loss:", results[0])
print("Test Accuracy:", results[1])

print("\n===== GENERATING PREDICTIONS =====")

probabilities = model.predict(test_dataset).flatten()

y_pred = (probabilities >= 0.5).astype(int)
y_true = test_df["label"].astype(int).values

print("\nAccuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\n===== TESTING COMPLETED =====")
