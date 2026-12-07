import numpy as np

def combine_features(
    image_features,
    text_features
):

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

    return fused_features