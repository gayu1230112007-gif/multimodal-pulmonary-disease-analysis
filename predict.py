
import os
import pickle
import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Model, load_model

# ==========================================
# MULTIMODAL PREDICTION MODULE
# ==========================================

print("\n====================================")
print("MULTIMODAL PULMONARY AI PREDICTION")
print("====================================")

BASE_DIR = os.getcwd()

MODEL_DIR = os.path.join(BASE_DIR, "models")

CNN_MODEL_PATH = os.path.join(
    MODEL_DIR, "best_cnn_model.keras"
)

CLASSIFIER_PATH = os.path.join(
    MODEL_DIR, "multimodal_classifier.pkl"
)

VECTORIZER_PATH = os.path.join(
    MODEL_DIR, "tfidf_vectorizer.pkl"
)

IMAGE_SIZE = (224, 224)
EXPECTED_FEATURES = 3064


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

print("\n===== LOADING TRAINED MODELS =====")

for path in [
    CNN_MODEL_PATH,
    CLASSIFIER_PATH,
    VECTORIZER_PATH
]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required model file not found: {path}"
        )

cnn_model = load_model(
    CNN_MODEL_PATH,
    compile=False
)

# Use the same feature layer used during
# training feature extraction.
feature_extractor = Model(
    inputs=cnn_model.inputs,
    outputs=cnn_model.layers[-2].output
)

with open(CLASSIFIER_PATH, "rb") as file:
    classifier = pickle.load(file)

with open(VECTORIZER_PATH, "rb") as file:
    vectorizer = pickle.load(file)

print("CNN model loaded")
print("CNN feature extractor loaded")
print("Multimodal classifier loaded")
print("TF-IDF vectorizer loaded")


# ==========================================
# EXTRACT IMAGE FEATURES
# ==========================================

def extract_image_features(image_path):

    print("\n===== IMAGE FEATURE EXTRACTION =====")

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            "Image file does not exist: " + image_path
        )

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            "Unable to read the selected image"
        )

    image = cv2.resize(
        image,
        IMAGE_SIZE
    )

    image = image.astype("float32") / 255.0

    image = np.expand_dims(image, axis=-1)
    image = np.expand_dims(image, axis=0)

    features = feature_extractor.predict(
        image,
        verbose=0
    )

    features = features.reshape(1, -1)

    print("Image feature shape:", features.shape)

    if features.shape[1] != 64:
        raise ValueError(
            "Expected 64 image features"
        )

    return features


# ==========================================
# EXTRACT CLINICAL TEXT FEATURES
# ==========================================

def extract_text_features(clinical_text):

    print("\n===== TEXT FEATURE EXTRACTION =====")

    if not clinical_text.strip():
        raise ValueError(
            "Clinical text cannot be empty"
        )

    features = vectorizer.transform(
        [clinical_text]
    )

    features = features.toarray().astype(
        np.float32
    )

    print("Text feature shape:", features.shape)

    if features.shape[1] != 3000:
        raise ValueError(
            "Expected 3000 text features"
        )

    return features


# ==========================================
# MULTIMODAL FEATURE FUSION
# ==========================================

def combine_features(image_features, text_features):

    print("\n===== MULTIMODAL FEATURE FUSION =====")

    fused_features = np.concatenate(
        [
            image_features,
            text_features
        ],
        axis=1
    )

    print(
        "Combined feature shape:",
        fused_features.shape
    )

    if fused_features.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            "Expected 3064 combined features"
        )

    return fused_features


# ==========================================
# PREDICT DISEASE CLASS
# ==========================================

def predict_pulmonary_condition(
    image_path,
    clinical_text
):

    image_features = extract_image_features(
        image_path
    )

    text_features = extract_text_features(
        clinical_text
    )

    fused_features = combine_features(
        image_features,
        text_features
    )

    print("\n===== FINAL PREDICTION =====")

    prediction = classifier.predict(
        fused_features
    )[0]

    probabilities = classifier.predict_proba(
        fused_features
    )[0]

    class_index = list(
        classifier.classes_
    ).index(prediction)

    confidence = probabilities[class_index] * 100

    if prediction == 0:
        result = "Normal"
    elif prediction == 1:
        result = "Abnormal"
    else:
        result = "Unknown"

    print("\n====================================")
    print("PULMONARY ANALYSIS RESULT")
    print("====================================")

    print("Prediction:", result)
    print("Model confidence: {:.2f}%".format(confidence))

    print("\nClass probabilities:")

    for label, probability in zip(
        classifier.classes_,
        probabilities
    ):

        class_name = (
            "Normal" if label == 0 else "Abnormal"
        )

        print(
            "{}: {:.2f}%".format(
                class_name,
                probability * 100
            )
        )

    print("\n====================================")
    print("PREDICTION COMPLETED")
    print("====================================")

    print(
        "Research prototype only. "
        "This result is not a medical diagnosis."
    )

    return result, confidence


# ==========================================
# USER INPUT
# ==========================================

if __name__ == "__main__":

    print("\nEnter the chest X-ray image path:")

    image_path = input(
        "Image path: "
    ).strip().strip('"')

    print("\nEnter clinical text:")

    clinical_text = input(
        "Clinical text: "
    ).strip()

    try:

        result, confidence = predict_pulmonary_condition(
            image_path,
            clinical_text
        )

    except Exception as error:

        print("\nPREDICTION ERROR:")
        print(error)
