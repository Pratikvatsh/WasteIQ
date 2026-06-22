from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def build_datasets(data_dir: Path, image_size: int, batch_size: int, seed: int):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )

    options = tf.data.Options()
    options.experimental_deterministic = False
    train_ds = train_ds.with_options(options).cache().shuffle(1024, seed=seed).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def compute_class_weights(data_dir: Path) -> dict[int, float]:
    counts = np.array([len(list((data_dir / class_name).glob("*"))) for class_name in CLASS_NAMES], dtype=np.float32)
    total = float(counts.sum())
    weights = total / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    return {index: float(weight) for index, weight in enumerate(weights)}


def build_model(image_size: int, dropout: float, fine_tune_at: int | None = None) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.08)(x)
    x = tf.keras.layers.RandomZoom(0.12)(x)
    x = tf.keras.layers.RandomContrast(0.12)(x)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = fine_tune_at is not None
    if fine_tune_at is not None:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="waste_mobilenetv2")


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[
            "accuracy",
            tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top_2_accuracy"),
        ],
    )


def main() -> None:
    parser = ArgumentParser(description="Train an improved MobileNetV2 waste classifier.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "waste_classifier_mobilenetv2.keras")
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    train_ds, val_ds = build_datasets(args.data_dir, args.image_size, args.batch_size, args.seed)
    class_weights = compute_class_weights(args.data_dir)

    model = build_model(args.image_size, dropout=0.35)
    compile_model(model, learning_rate=1e-3)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.35, patience=2, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(args.output, monitor="val_accuracy", save_best_only=True),
    ]

    print("Class weights:", class_weights)
    print("Training transfer-learning head...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    if args.fine_tune_epochs > 0:
        print("Fine-tuning upper MobileNetV2 layers...")
        model = build_model(args.image_size, dropout=0.4, fine_tune_at=110)
        if args.output.exists():
            try:
                model = tf.keras.models.load_model(args.output)
                base_model = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
                base_model.trainable = True
                for layer in base_model.layers[:110]:
                    layer.trainable = False
            except Exception:
                pass
        compile_model(model, learning_rate=1e-5)
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
        )

    model.save(args.output)
    print(f"Saved improved model to: {args.output}")


if __name__ == "__main__":
    main()
