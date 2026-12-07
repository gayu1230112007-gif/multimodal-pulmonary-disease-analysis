import joblib
import numpy as np

from src.config import MODEL_DIR
from outputs.features.image_feature_extraction import (
    extract_image_features
)
from outputs.features.text_feature_extraction import prepare_texts
from outputs.features.feature_fusion import combine_features

def predict_disease(image_path, clinical_text):

    classifier = joblib.load(
        MODEL_DIR / "classifier.pkl"
    )

    vectorizer = joblib.load(
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    image_features = extract_image_features(
        [image_path]
    )

    cleaned_text = prepare_texts(
        [clinical_text]
    )

    text_features = vectorizer.transform(
        cleaned_text
    ).toarray()

    combined = combine_features(
        image_features,
        text_features
    )

    prediction = classifier.predict(
        combined
    )

    return prediction[0]