"""
Binary Currency Classifier Trainer (Genuine vs. Fake)
Optimized for Intel Core 5 CPU without CUDA acceleration.

Safety: Reads strictly from local physical directories:
  - ./dataset/genuine/ (recursively across all denomination folders)
  - ./dataset/fake/
No synthetic or placeholder images are generated or fetched.

Optimizations:
  - Explicit CPU execution (tf.device('/CPU:0'))
  - Lightweight 224x224 input resolution
  - Batch size: 8 to prevent RAM paging / memory overloads
  - MobileNetV2 base transfer learning with frozen backbone
  - 2-class softmax classification head (Genuine vs Fake)
"""

import os
import sys
import json
import glob
import logging
from typing import List, Tuple
import numpy as np
import cv2

# Set CPU-only execution explicitly before TensorFlow initializes
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainBinary")

# Hyperparameters (Optimized for Intel Core 5 CPU)
IMG_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 6
LEARNING_RATE = 0.001
CLASSES = ["genuine", "fake"]
NUM_CLASSES = 2


def collect_local_dataset() -> Tuple[List[str], List[int]]:
    """
    Reads exclusively from existing local directories on disk:
      - ./dataset/genuine/ -> Class 0 ('genuine')
      - ./dataset/fake/    -> Class 1 ('fake')
    No images are synthesized, generated, or fetched.
    """
    genuine_dir = os.path.join("dataset", "genuine")
    fake_dir = os.path.join("dataset", "fake")
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    image_paths = []
    labels = []

    # 1. Collect Genuine images recursively
    if os.path.isdir(genuine_dir):
        for root, _, files in os.walk(genuine_dir):
            for f in files:
                if f.lower().endswith(valid_exts):
                    image_paths.append(os.path.join(root, f))
                    labels.append(0)  # 0 = genuine
    else:
        logger.error("Genuine directory not found: %s", genuine_dir)

    # 2. Collect Fake images recursively
    if os.path.isdir(fake_dir):
        for root, _, files in os.walk(fake_dir):
            for f in files:
                if f.lower().endswith(valid_exts):
                    image_paths.append(os.path.join(root, f))
                    labels.append(1)  # 1 = fake
    else:
        logger.error("Fake directory not found: %s", fake_dir)

    genuine_count = labels.count(0)
    fake_count = labels.count(1)

    logger.info("Local Physical Dataset Loaded:")
    logger.info("  -> Total Images:  %d", len(image_paths))
    logger.info("  -> Genuine Notes: %d", genuine_count)
    logger.info("  -> Fake Notes:    %d", fake_count)

    if len(image_paths) == 0:
        raise RuntimeError("No local dataset images found in ./dataset/genuine or ./dataset/fake!")

    return image_paths, labels


def load_and_preprocess_image(path: str) -> np.ndarray:
    """Loads image and resizes strictly to 224x224."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to read image at: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


def make_tf_dataset(paths: List[str], labels: List[int], is_training: bool = True) -> tf.data.Dataset:
    """
    Builds an efficient tf.data pipeline with CPU prefetching and batch_size=8.
    """
    def generator():
        indices = np.arange(len(paths))
        if is_training:
            np.random.shuffle(indices)
        for idx in indices:
            try:
                img = load_and_preprocess_image(paths[idx])
                lbl = labels[idx]
                yield img, lbl
            except Exception as e:
                logger.warning("Skipping damaged file %s: %s", paths[idx], e)

    output_signature = (
        tf.TensorSpec(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32)
    )

    ds = tf.data.Dataset.from_generator(generator, output_signature=output_signature)

    if is_training:
        # Lightweight CPU data augmentation
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.05),
        ])
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def build_binary_mobilenetv2() -> tf.keras.Model:
    """
    Constructs a lightweight MobileNetV2 transfer learning model:
      - Frozen pre-trained backbone
      - 2-class softmax classification head (Genuine vs Fake)
    """
    # Check if pre-trained MobileNetV2 exists in local models/
    local_model_path = os.path.join("models", "currency_mobilenetv2.keras")
    base_mobilenet = None

    if os.path.exists(local_model_path):
        try:
            logger.info("Extracting pre-trained MobileNetV2 weights from %s...", local_model_path)
            full_model = tf.keras.models.load_model(local_model_path)
            for layer in full_model.layers:
                if "mobilenetv2" in layer.name.lower():
                    base_mobilenet = layer
                    logger.info("Found MobileNetV2 layer: %s", layer.name)
                    break
        except Exception as e:
            logger.warning("Could not extract from local model: %s", e)

    if base_mobilenet is None:
        logger.info("Initializing MobileNetV2 base...")
        base_mobilenet = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            include_top=False,
            weights="imagenet"
        )

    # Freeze backbone weights for fast CPU training
    base_mobilenet.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    # MobileNetV2 expects [-1, 1] normalization
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(inputs)
    x = base_mobilenet(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="classification_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="BinaryCurrencyMobileNetV2")
    return model


def convert_to_tflite(keras_model_path: str, tflite_path: str):
    """Exports quantized lightweight TensorFlow Lite model for edge deployment."""
    logger.info("Converting model to TensorFlow Lite (.tflite)...")
    converter = tf.lite.TFLiteConverter.from_saved_model(keras_model_path) if os.path.isdir(keras_model_path) else None
    if converter is None:
        model = tf.keras.models.load_model(keras_model_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    size_kb = os.path.getsize(tflite_path) / 1024.0
    logger.info("TFLite model saved to %s (%.1f KB)", tflite_path, size_kb)


def main():
    print("\n" + "=" * 80)
    print("   AI SMART CURRENCY AUTHENTICATOR - BINARY CLASSIFIER TRAINING")
    print("   Architecture: MobileNetV2 Transfer Learning  |  Device: CPU (Intel Core 5)")
    print("=" * 80 + "\n")

    # Force CPU execution
    with tf.device("/CPU:0"):
        # 1. Load Local Dataset
        paths, labels = collect_local_dataset()

        # 2. Stratified Train / Validation Split (80% train, 20% validation)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            paths, labels, test_size=0.20, random_state=42, stratify=labels
        )

        logger.info("Data Split:")
        logger.info("  -> Training Samples:   %d (Batch size: %d)", len(train_paths), BATCH_SIZE)
        logger.info("  -> Validation Samples: %d", len(val_paths))

        train_ds = make_tf_dataset(train_paths, train_labels, is_training=True)
        val_ds = make_tf_dataset(val_paths, val_labels, is_training=False)

        steps_per_epoch = int(np.ceil(len(train_paths) / BATCH_SIZE))
        validation_steps = int(np.ceil(len(val_paths) / BATCH_SIZE))

        # 3. Build Model Architecture
        model = build_binary_mobilenetv2()
        model.summary()

        # 4. Compile Model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"]
        )

        # 5. Training Loop
        logger.info("Starting training loop (%d epochs on CPU)...", EPOCHS)
        history = model.fit(
            train_ds,
            epochs=EPOCHS,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_ds,
            validation_steps=validation_steps,
            verbose=1
        )

        # 6. Evaluation
        logger.info("Evaluating on validation dataset...")
        val_loss, val_acc = model.evaluate(val_ds, steps=validation_steps, verbose=0)
        print("\n" + "-" * 60)
        print(f"  [RESULT] Final Validation Accuracy: {val_acc * 100:.2f}%")
        print(f"  [RESULT] Final Validation Loss:     {val_loss:.4f}")
        print("-" * 60 + "\n")

        # 7. Save Models
        os.makedirs("models", exist_ok=True)
        keras_path = os.path.join("models", "currency_binary_mobilenetv2.keras")
        h5_path = os.path.join("models", "currency_binary_mobilenetv2.h5")
        tflite_path = os.path.join("models", "currency_binary_mobilenetv2.tflite")
        labels_path = os.path.join("models", "binary_labels.json")

        model.save(keras_path)
        logger.info("Saved Keras model: %s", keras_path)

        model.save(h5_path)
        logger.info("Saved H5 model: %s", h5_path)

        convert_to_tflite(keras_path, tflite_path)

        # Save class label map
        label_map = {0: "genuine", 1: "fake"}
        with open(labels_path, "w") as f:
            json.dump(label_map, f, indent=2)
        logger.info("Saved label map: %s", labels_path)

        print("=" * 80)
        print("  [SUCCESS] Binary Currency Classification Model Trained & Saved!")
        print(f"  - Keras model:  {keras_path}")
        print(f"  - TFLite model: {tflite_path}")
        print(f"  - Labels:       {labels_path}")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
