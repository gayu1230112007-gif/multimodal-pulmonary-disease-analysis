from sklearn.ensemble import RandomForestClassifier

def create_classifier():

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    return model