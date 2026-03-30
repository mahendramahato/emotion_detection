import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


DEFAULT_DATASET_DIR = Path("datasets/emotions")
DEFAULT_MODEL_DIR = Path("models")
IMAGE_SIZE = (48, 48)
BATCH_SIZE = 16
EPOCHS = 12
CPU_THREADS = 2


def build_model(num_classes: int) -> keras.Model:
    model = keras.Sequential()
    input_shape = (IMAGE_SIZE[0], IMAGE_SIZE[1], 1)

    model.add(layers.Input(shape=input_shape))
    model.add(layers.Rescaling(1.0 / 255))
    model.add(layers.RandomFlip("horizontal"))
    model.add(layers.RandomRotation(0.08))
    model.add(layers.RandomZoom(0.08))
    model.add(layers.RandomContrast(0.12))

    model.add(layers.Conv2D(64, (5, 5), activation="relu", padding="same"))
    model.add(layers.Conv2D(64, (5, 5), activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Conv2D(128, (5, 5), activation="relu", padding="same"))
    model.add(layers.Conv2D(128, (5, 5), activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Conv2D(256, (3, 3), activation="relu", padding="same"))
    model.add(layers.Conv2D(256, (3, 3), activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Flatten())
    model.add(layers.Dense(256))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes))
    model.add(layers.Activation("softmax"))

    model.compile(
        loss="categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        metrics=["accuracy"],
    )
    return model


def get_class_weights(dataset_dir: Path, class_names: list[str]) -> dict[int, float]:
    counts = []
    for class_name in class_names:
        class_dir = dataset_dir / class_name
        image_count = sum(1 for path in class_dir.rglob("*") if path.is_file())
        counts.append(image_count)

    total = sum(counts)
    num_classes = len(class_names)
    class_weights = {
        index: total / (num_classes * max(count, 1))
        for index, count in enumerate(counts)
    }
    return class_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train emotion classifier from a directory of face images."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Folder containing class subfolders of images.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Where to save trained model artifacts.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=CPU_THREADS,
        help="Thread count for TensorFlow CPU ops.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_dir = args.dataset_dir
    model_dir = args.model_dir

    tf.config.threading.set_intra_op_parallelism_threads(args.cpu_threads)
    tf.config.threading.set_inter_op_parallelism_threads(args.cpu_threads)

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_dir}. Run capture_faces.py first."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    class_weights = get_class_weights(dataset_dir, class_names)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    model = build_model(num_classes)

    model_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_dir / "emotion_classifier_best.keras"

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=0,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=0,
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    model_path = model_dir / "emotion_classifier.keras"
    labels_path = model_dir / "labels.txt"

    model.save(model_path)
    labels_path.write_text("\n".join(class_names), encoding="utf-8")
    print(f"Saved model to {model_path}")
    print(f"Saved labels to {labels_path}")


if __name__ == "__main__":
    main()
