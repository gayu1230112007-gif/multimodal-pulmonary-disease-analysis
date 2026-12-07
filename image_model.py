
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_train_dataset.csv"
)

TEST_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "candidate_test_dataset.csv"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ==========================================
# 2. LOAD AND PREPROCESS X-RAY IMAGE
# ==========================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_png(
        image,
        channels=1
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


# ==========================================
# 3. CREATE TENSORFLOW DATASET
# ==========================================

def create_dataset(dataframe, shuffle=False):

    image_paths = dataframe["image_path"].astype(str).values

    labels = dataframe["label"].astype("float32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ==========================================
# 4. BUILD CNN MODEL
# ==========================================

def build_cnn_model():

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(224, 224, 1)
        ),

        # First convolution block
        tf.keras.layers.Conv2D(
            16,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # Second convolution block
        tf.keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # Third convolution block
        tf.keras.layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # Feature extraction
        tf.keras.layers.GlobalAveragePooling2D(),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.3),

        # Binary classification
        tf.keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="binary_crossentropy",

        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

    return model


# ==========================================
# 5. MAIN TRAINING PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\n===== LOADING CANDIDATE DATASET =====")

    # Check files
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Testing file not found: {TEST_FILE}"
        )

    train_df = pd.read_csv(TRAIN_FILE)

    test_df = pd.read_csv(TEST_FILE)

    required_columns = [
        "image_path",
        "report_id",
        "label"
    ]

    for column in required_columns:

        if column not in train_df.columns:
            raise ValueError(
                f"Missing column in training data: {column}"
            )

        if column not in test_df.columns:
            raise ValueError(
                f"Missing column in testing data: {column}"
            )

    print("Training images:", len(train_df))
    print("Testing images:", len(test_df))

    # Check labels
    print("\nTraining label distribution:")
    print(train_df["label"].value_counts().sort_index())

    print("\nTesting label distribution:")
    print(test_df["label"].value_counts().sort_index())

    # Verify report separation
    train_test_overlap = (
        set(train_df["report_id"]) &
        set(test_df["report_id"])
    )

    print(
        "\nTraining-testing report overlap:",
        len(train_test_overlap)
    )

    if len(train_test_overlap) > 0:
        raise ValueError(
            "Report leakage detected! Stop training."
        )

    # ==========================================
    # 6. CREATE VALIDATION DATASET
    # ==========================================

    print("\n===== CREATING VALIDATION DATASET =====")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=SEED
    )

    train_indices, val_indices = next(
        splitter.split(
            train_df,
            train_df["label"],
            groups=train_df["report_id"]
        )
    )

    training_df = train_df.iloc[
        train_indices
    ].copy()

    validation_df = train_df.iloc[
        val_indices
    ].copy()

    # ==========================================
    # 7. NORMALIZE SAMPLE WEIGHTS
    # ==========================================

    report_view_counts = training_df.groupby(
        "report_id"
    )["report_id"].transform("count")

    # Equal total weight per report
    training_df["sample_weight"] = (
        1.0 / report_view_counts
    )

    # Normalize average sample weight to 1
    training_df["sample_weight"] = (
        training_df["sample_weight"] /
        training_df["sample_weight"].mean()
    )

    print("\n===== TRAINING LABEL CHECK =====")
    print(training_df["label"].value_counts().sort_index())

    print("\n===== VALIDATION LABEL CHECK =====")
    print(validation_df["label"].value_counts().sort_index())

    print("\n===== NORMALIZED SAMPLE WEIGHT CHECK =====")
    print(training_df["sample_weight"].describe())

    print(
        "\nAverage sample weight:",
        training_df["sample_weight"].mean()
    )

    # ==========================================
    # 8. VERIFY REPORT SEPARATION
    # ==========================================

    training_reports = set(training_df["report_id"])

    validation_reports = set(validation_df["report_id"])

    testing_reports = set(test_df["report_id"])

    print("\nTraining reports:", len(training_reports))
    print("Validation reports:", len(validation_reports))
    print("Testing reports:", len(testing_reports))

    print(
        "Training-validation overlap:",
        len(training_reports & validation_reports)
    )

    print(
        "Training-testing overlap:",
        len(training_reports & testing_reports)
    )

    print(
        "Validation-testing overlap:",
        len(validation_reports & testing_reports)
    )

    if (
        training_reports & validation_reports
        or training_reports & testing_reports
        or validation_reports & testing_reports
    ):
        raise ValueError(
            "Report overlap detected. Training stopped."
        )

    # ==========================================
    # 9. CREATE TRAINING PIPELINE
    # ==========================================

    print("\n===== PREPARING IMAGE DATA =====")

    train_dataset = tf.data.Dataset.from_tensor_slices(

        (
            training_df["image_path"].astype(str).values,

            training_df["label"].astype("float32").values,

            training_df["sample_weight"].astype("float32").values
        )
    )

    train_dataset = train_dataset.shuffle(
        len(training_df),
        seed=SEED
    )

    def load_weighted_image(image_path, label, weight):

        image, label = load_image(
            image_path,
            label
        )

        return image, label, weight

    train_dataset = train_dataset.map(
        load_weighted_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    train_dataset = train_dataset.batch(BATCH_SIZE)

    train_dataset = train_dataset.prefetch(
        tf.data.AUTOTUNE
    )

    val_dataset = create_dataset(validation_df)

    test_dataset = create_dataset(test_df)

    print("Training pipeline ready.")
    print("Validation pipeline ready.")
    print("Testing pipeline ready.")

    # ==========================================
    # 10. BUILD CNN MODEL
    # ==========================================

    print("\n===== BUILDING CNN MODEL =====")

    model = build_cnn_model()

    model.summary()

    # ==========================================
    # 11. TRAIN CNN MODEL
    # ==========================================

    print("\n===== STARTING CNN TRAINING =====")

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                MODEL_DIR / "best_cnn_model.keras"
            ),
            monitor="val_loss",
            save_best_only=True
        )
    ]

    history = model.fit(

        train_dataset,

        validation_data=val_dataset,

        epochs=10,

        callbacks=callbacks
    )

    # ==========================================
    # 12. DISPLAY TRAINING HISTORY
    # ==========================================

    print("\n===== TRAINING HISTORY =====")

    for epoch in range(len(history.history["loss"])):

        print(f"\nEpoch {epoch + 1}")

        print(
            "Training Loss:",
            history.history["loss"][epoch]
        )

        print(
            "Validation Loss:",
            history.history["val_loss"][epoch]
        )

        print(
            "Training Accuracy:",
            history.history["accuracy"][epoch]
        )

        print(
            "Validation Accuracy:",
            history.history["val_accuracy"][epoch]
        )

    # ==========================================
    # 13. SAVE FINAL MODEL
    # ==========================================

    final_model_path = (
        MODEL_DIR / "cnn_image_model.keras"
    )

    model.save(final_model_path)

    print("\nCNN MODEL TRAINING COMPLETED")

    print(
        "Best model:",
        MODEL_DIR / "best_cnn_model.keras"
    )

    print(
        "Final model:",
        final_model_path
    )

    # ==========================================
    # 14. EVALUATE TEST DATASET
    # ==========================================

    print("\n===== CNN TEST EVALUATION =====")

    test_results = model.evaluate(
        test_dataset,
        return_dict=True
    )

    for metric, value in test_results.items():

        print(f"{metric}: {value:.4f}")

    print("\n===== CNN PIPELINE COMPLETED =====")
