import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input
)

from src.image_preprocessing import preprocess_image

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

base_model.trainable = False

def extract_image_features(image_paths):

    images = []

    for path in image_paths:

        image = preprocess_image(path)

        images.append(image)

    images = np.array(
        images,
        dtype=np.float32
    )

    images = preprocess_input(images)

    features = base_model.predict(
        images,
        verbose=1,
        batch_size=16
    )

    print(
        "Image feature shape:",
        features.shape
    )

    return features