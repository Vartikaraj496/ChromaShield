"""
Module B Training Script: Train MobileNetV2 Terrain Classifier.

Organize your dataset as:
    dataset/
      vegetation/   (green plants, grass, trees, foliage images)
      sand/         (sand, dry soil, desert, dry terrain images)

Run on Windows:
    python train_model.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, UnidentifiedImageError

from config import (
    DATASET_DIR,
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
)


def scan_dataset(dataset_dir: Path) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """
    Scan dataset/vegetation and dataset/sand for valid vs unreadable image files.
    """
    expected_classes = ["vegetation", "sand"]
    valid_files: Dict[str, List[Path]] = {cls: [] for cls in expected_classes}
    invalid_files: Dict[str, List[Path]] = {cls: [] for cls in expected_classes}

    for cls in expected_classes:
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            continue
        for file_path in sorted(cls_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(file_path) as img:
                    img.verify()
                valid_files[cls].append(file_path)
            except (UnidentifiedImageError, OSError, ValueError):
                invalid_files[cls].append(file_path)

    return valid_files, invalid_files


def print_dataset_instructions(dataset_dir: Path, counts: Dict[str, int]) -> None:
    """Print clear beginner-friendly instructions when dataset is incomplete."""
    print("\n" + "=" * 68)
    print("DATASET NOT READY FOR TRAINING")
    print("=" * 68)
    print(f"Dataset directory checked: {dataset_dir}")
    print(f"  - vegetation/ : {counts.get('vegetation', 0)} valid image(s)")
    print(f"  - sand/       : {counts.get('sand', 0)} valid image(s)")
    print("\nTo train the MobileNetV2 terrain classifier:")
    print("  1. Collect photos (JPG/PNG) of green vegetation and dry sand terrain.")
    print("     Recommended: at least 30-100 images per class (minimum 5 per class).")
    print("  2. Place vegetation images inside:")
    print(f"     {dataset_dir / 'vegetation'}")
    print("  3. Place sand / dry terrain images inside:")
    print(f"     {dataset_dir / 'sand'}")
    print("  4. Re-run: python train_model.py")
    print("=" * 68 + "\n")


def build_mobilenetv2_model(num_classes: int, learning_rate: float):
    """Build a MobileNetV2 transfer-learning model for binary terrain classification."""
    import tensorflow as tf

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze ImageNet backbone for fast, stable training

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="terrain_image")
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="terrain_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ChromaShield_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(
    dataset_dir: Path,
    output_model_path: Path,
    metadata_path: Path,
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    validation_split: float = 0.2,
    min_images_per_class: int = 5,
) -> bool:
    """Validate dataset, train MobileNetV2 with train/val split, and save artifacts."""
    valid_files, invalid_files = scan_dataset(dataset_dir)
    counts = {cls: len(paths) for cls, paths in valid_files.items()}

    for cls, bad in invalid_files.items():
        if bad:
            print(f"[WARNING] Skipped {len(bad)} unreadable image(s) in {cls}/.")

    if counts["vegetation"] < min_images_per_class or counts["sand"] < min_images_per_class:
        print_dataset_instructions(dataset_dir, counts)
        return False

    if counts["vegetation"] < 25 or counts["sand"] < 25:
        print(
            "[TIP] Training with fewer than 25 images per class works for quick tests, "
            "but 50-100+ varied images per class is recommended for reliable demo accuracy."
        )

    import tensorflow as tf

    print(
        f"\nStarting MobileNetV2 training with {counts['vegetation']} vegetation and "
        f"{counts['sand']} sand images..."
    )

    train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=["sand", "vegetation"],  # Fixed alphabetical order
        validation_split=validation_split,
        subset="both",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
    )

    class_names = list(train_ds.class_names)

    # Data augmentation helps small college-project datasets generalize better
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="terrain_augmentation",
    )

    def prepare_train(images, labels):
        images = augmentation(images, training=True)
        images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
        return images, labels

    def prepare_val(images, labels):
        images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
        return images, labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(prepare_train, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(prepare_val, num_parallel_calls=autotune).prefetch(autotune)

    model = build_mobilenetv2_model(num_classes=len(class_names), learning_rate=learning_rate)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    model.save(output_model_path)

    metadata = {
        "model_name": "ChromaShield MobileNetV2",
        "class_names": class_names,
        "image_size": list(IMAGE_SIZE),
        "train_counts": counts,
        "validation_split": validation_split,
        "epochs_requested": epochs,
        "epochs_completed": len(history.history.get("loss", [])),
        "val_loss": round(float(val_loss), 4),
        "val_accuracy": round(float(val_accuracy), 4),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print("\nTraining complete!")
    print(f"  Saved model    : {output_model_path}")
    print(f"  Saved metadata : {metadata_path}")
    print(f"  Val accuracy   : {val_accuracy * 100:.2f}%")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ChromaShield MobileNetV2 terrain model.")
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR, help="Path to dataset directory")
    parser.add_argument("--output-model", type=Path, default=DEFAULT_MODEL_PATH, help="Output .keras model path")
    parser.add_argument("--metadata", type=Path, default=MODEL_METADATA_PATH, help="Output metadata JSON path")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--min-images", type=int, default=5, help="Minimum valid images required per class")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    success = train(
        dataset_dir=args.data_dir,
        output_model_path=args.output_model,
        metadata_path=args.metadata,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        min_images_per_class=args.min_images,
    )
    raise SystemExit(0 if success else 1)
