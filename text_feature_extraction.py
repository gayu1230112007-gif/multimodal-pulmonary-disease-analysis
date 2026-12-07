from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from src.text_preprocessing import preprocess_text

def prepare_texts(texts):

    return [
        preprocess_text(text)
        for text in texts
    ]

def create_text_vectorizer():

    return TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2)
    )