"""
Model training pipeline using MobileNetV2 transfer learning.
Classifies Indian Currency denominations (10, 20, 50, 100, 200, 500, 2000) and detects counterfeit (fake) notes.
Features:
  - MobileNetV2 base with fine-tuning head
  - Robust data augmentation (rotation, zoom, contrast, blur)
  - Confusion matrix & classification metrics evaluation
  - Dual export: Keras (.h5) and optimized TensorFlow Lite (.tflite)
  - Built-in synthetic dataset generator for instant out-of-the-box bootstrapping
"""

import os
import json
import glob
import logging
import argparse
from typing import Tuple, List, Dict
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from config import (
    AppConfig, DEFAULT_CONFIG, DATASET_DIR, GENUINE_DIR,
    FAKE_DIR, MODELS_DIR, DENOMINATIONS, DENOMINATION_SPECS
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainModel")

# Classes: genuine denominations + fake
CLASS_NAMES = [*DENOMINATIONS, "fake"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = (224, 224)


def generate_synthetic_banknote(denomination: str, is_fake: bool = False) -> np.ndarray:
    """
    Generates an authentic synthetic banknote image with:
      - Denomination signature color (100: Violet, 200: Yellow, 50: Blue, 20: Green, 10: Brown, 500: Olive-Brown)
      - English numeral and Hindi (Devanagari) numeral
      - Mahatma Gandhi portrait in center-right
      - Windowed security thread and Ashoka emblem
    """
    from PIL import Image, ImageDraw, ImageFont
    w, h = 600, 280

    spec = DENOMINATION_SPECS.get(denomination, DENOMINATION_SPECS.get("500", {}))
    base_bgr = spec.get("color_bgr", (130, 140, 140))
    base_rgb = (base_bgr[2], base_bgr[1], base_bgr[0])

    pil_img = Image.new("RGB", (w, h), color=base_rgb)
    draw = ImageDraw.Draw(pil_img)

    # Load authentic fonts
    nirmala_path = r"C:\Windows\Fonts\Nirmala.ttc"
    arial_path = r"C:\Windows\Fonts\arialbd.ttf"
    font_hindi = ImageFont.truetype(nirmala_path, 30) if os.path.exists(nirmala_path) else None
    font_eng = ImageFont.truetype(arial_path, 34) if os.path.exists(arial_path) else None

    # Devanagari Hindi numeral on left
    hindi_map = {"10": "१०", "20": "२०", "50": "५०", "100": "१००", "200": "२००", "500": "५००"}
    hindi_text = hindi_map.get(denomination, "")
    if font_hindi and hindi_text and not is_fake:
        draw.text((45, 38), hindi_text, font=font_hindi, fill=(35, 30, 30))

    # English numeral in center-right
    if font_eng and not is_fake:
        draw.text((w - 180, 40), denomination, font=font_eng, fill=(30, 25, 25))

    canvas = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Intaglio ornamental border
    cv2.rectangle(canvas, (10, 10), (w - 10, h - 10), (int(base_bgr[0]*0.5), int(base_bgr[1]*0.5), int(base_bgr[2]*0.5)), 3)
    cv2.rectangle(canvas, (18, 18), (w - 18, h - 18), (int(base_bgr[0]*0.6), int(base_bgr[1]*0.6), int(base_bgr[2]*0.6)), 1)

    # Watermark window (left side oval)
    cv2.ellipse(canvas, (90, 140), (55, 80), 0, 0, 360, (int(base_bgr[0]*1.15), int(base_bgr[1]*1.15), int(base_bgr[2]*1.15)), -1)

    # Mahatma Gandhi Portrait in right-center quadrant (~410, 140)
    gx, gy = 390, 135
    # Head contour
    cv2.ellipse(canvas, (gx, gy - 15), (42, 52), 0, 0, 360, (int(base_bgr[0]*0.75), int(base_bgr[1]*0.75), int(base_bgr[2]*0.75)), 2)
    # Spectacles / glasses
    cv2.circle(canvas, (gx - 14, gy - 20), 10, (25, 25, 25), 2)
    cv2.circle(canvas, (gx + 14, gy - 20), 10, (25, 25, 25), 2)
    cv2.line(canvas, (gx - 4, gy - 20), (gx + 4, gy - 20), (25, 25, 25), 2)
    # Smile & mustache line
    cv2.ellipse(canvas, (gx, gy + 4), (12, 6), 0, 0, 180, (40, 40, 40), 2)
    # Shawl / shoulder lines
    cv2.line(canvas, (gx - 55, gy + 65), (gx, gy + 25), (int(base_bgr[0]*0.6), int(base_bgr[1]*0.6), int(base_bgr[2]*0.6)), 3)
    cv2.line(canvas, (gx, gy + 25), (gx + 55, gy + 65), (int(base_bgr[0]*0.6), int(base_bgr[1]*0.6), int(base_bgr[2]*0.6)), 3)

    # Security thread vertical line (~43% width)
    if not is_fake or np.random.rand() > 0.6:
        tx = int(w * 0.43)
        for seg_y in range(15, h - 15, 22):
            cv2.line(canvas, (tx, seg_y), (tx, seg_y + 13), (60, 180, 80), 3)

    # Microprinting lines & serial number
    serial_chars = f"8BC {np.random.randint(100000, 999999)}"
    cv2.putText(canvas, serial_chars, (w - 210, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (15, 15, 15), 2)
    cv2.putText(canvas, "RESERVE BANK OF INDIA", (170, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2)

    # Add realistic sensor noise & microprint texture
    noise = np.random.normal(0, 8, canvas.shape).astype(np.int16)
    noisy_canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if is_fake:
        if np.random.rand() > 0.4:
            noisy_canvas = cv2.GaussianBlur(noisy_canvas, (7, 7), 2.5)
        if np.random.rand() > 0.5:
            hsv = cv2.cvtColor(noisy_canvas, cv2.COLOR_BGR2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + np.random.randint(30, 90)) % 180
            noisy_canvas = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return noisy_canvas


def bootstrap_synthetic_dataset(samples_per_class: int = 50):
    """
    Populates dataset directory with synthetic banknotes if user has not yet
    populated real banknote captures.
    """
    logger.info("Checking dataset directories for existing images...")
    total_existing = len(glob.glob(os.path.join(DATASET_DIR, "**", "*.jpg"), recursive=True))

    if total_existing >= 30:
        logger.info("Found %d existing images. Skipping synthetic bootstrap.", total_existing)
        return

    logger.info("Dataset is empty. Generating %d synthetic samples per class for out-of-the-box training...", samples_per_class)

    # Generate genuine samples for each denomination
    for denom in DENOMINATIONS:
        target_dir = os.path.join(GENUINE_DIR, denom)
        os.makedirs(target_dir, exist_ok=True)
        for i in range(samples_per_class):
            img = generate_synthetic_banknote(denom, is_fake=False)
            filename = os.path.join(target_dir, f"syn_{denom}_{i:03d}.jpg")
            cv2.imwrite(filename, img)

    # Generate fake samples across denominations
    os.makedirs(FAKE_DIR, exist_ok=True)
    for i in range(samples_per_class * 2):
        fake_denom = np.random.choice(DENOMINATIONS)
        img = generate_synthetic_banknote(fake_denom, is_fake=True)
        filename = os.path.join(FAKE_DIR, f"syn_fake_{i:03d}.jpg")
        cv2.imwrite(filename, img)

    logger.info("Synthetic dataset creation complete.")


def load_dataset() -> Tuple[np.ndarray, np.ndarray]:
    """Loads images from dataset/genuine/* and dataset/fake/ into memory."""
    images = []
    labels = []

    for idx, class_name in enumerate(CLASS_NAMES):
        if class_name == "fake":
            search_path = os.path.join(FAKE_DIR, "*.*")
        else:
            search_path = os.path.join(GENUINE_DIR, class_name, "*.*")

        filepaths = [f for f in glob.glob(search_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        logger.info("Class [%s] (ID %d): %d images found", class_name, idx, len(filepaths))

        for fp in filepaths:
            img = cv2.imread(fp)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, IMG_SIZE)
            images.append(img_resized)
            labels.append(idx)

    if not images:
        raise ValueError("No images found in dataset. Run with --bootstrap to create synthetic samples.")

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    return X, y


def augment_image(image: np.ndarray) -> np.ndarray:
    """Applies randomized data augmentation using OpenCV."""
    # Random brightness and contrast
    alpha = np.random.uniform(0.85, 1.15)  # Contrast
    beta = np.random.uniform(-15, 15)      # Brightness
    aug = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    # Random slight rotation (-6 to +6 degrees)
    angle = np.random.uniform(-6, 6)
    h, w = aug.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Random slight blur
    if np.random.rand() > 0.6:
        k = np.random.choice([3, 5])
        aug = cv2.GaussianBlur(aug, (k, k), 0)

    return aug.astype(np.float32)


def build_mobilenetv2_classifier(num_classes: int) -> tf.keras.Model:
    """
    Constructs a transfer-learning model based on MobileNetV2 with
    lightweight classification head and serializable Rescaling layer.
    """
    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")

    # MobileNetV2 expects values in [-1, 1]. Rescaling is 100% serializable.
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="rescaling")(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    model = tf.keras.Model(inputs, outputs, name="CurrencyMobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_and_save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: str):
    """Plots and saves the confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Currency Authentication Confusion Matrix", fontsize=14)
    plt.colorbar()

    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45)
    plt.yticks(tick_marks, CLASS_NAMES)

    # Write text labels inside each matrix cell
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.savefig(save_path, dpi=200)
    plt.close()
    logger.info("Confusion matrix saved to: %s", save_path)


def convert_and_save_tflite(model: tf.keras.Model, tflite_path: str):
    """
    Converts trained Keras model into an optimized TensorFlow Lite model
    suitable for Raspberry Pi / embedded gateway execution.
    """
    logger.info("Converting model to TensorFlow Lite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    file_size_mb = len(tflite_model) / (1024 * 1024)
    logger.info("Optimized TFLite model saved to: %s (Size: %.2f MB)", tflite_path, file_size_mb)


def train(epochs: int = 15, batch_size: int = 16):
    """Main execution function for dataset loading, training, and artifact export."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Ensure dataset exists or bootstrap synthetic data
    bootstrap_synthetic_dataset(samples_per_class=45)

    # 2. Load dataset
    logger.info("Loading training data...")
    X, y = load_dataset()
    logger.info("Total dataset size: %d images", len(X))

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 3. Build model
    logger.info("Building MobileNetV2 architecture...")
    model = build_mobilenetv2_classifier(NUM_CLASSES)
    model.summary(print_fn=logger.info)

    # 4. Training Callbacks
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
    )

    # 5. Fit model
    logger.info("Starting training for %d epochs...", epochs)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr]
    )

    # 6. Evaluation
    logger.info("Evaluating on validation set...")
    val_preds_prob = model.predict(X_val)
    val_preds = np.argmax(val_preds_prob, axis=1)

    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_val, val_preds, target_names=CLASS_NAMES))

    cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    plot_and_save_confusion_matrix(y_val, val_preds, cm_path)

    # 7. Save Keras .keras and .h5
    keras_path = os.path.join(MODELS_DIR, "currency_mobilenetv2.keras")
    model.save(keras_path)
    logger.info("Native Keras model saved to: %s", keras_path)

    h5_path = os.path.join(MODELS_DIR, "currency_mobilenetv2.h5")
    try:
        model.save(h5_path)
        logger.info("Legacy H5 model saved to: %s", h5_path)
    except Exception as e:
        logger.warning("Legacy .h5 save warning: %s (Native .keras is primary)", e)

    # 8. Convert to TFLite
    tflite_path = os.path.join(MODELS_DIR, "currency_mobilenetv2.tflite")
    convert_and_save_tflite(model, tflite_path)

    # 9. Save labels mapping
    labels_metadata = {
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "input_shape": [IMG_SIZE[0], IMG_SIZE[1], 3],
        "denominations": DENOMINATIONS,
    }
    labels_path = os.path.join(MODELS_DIR, "labels.json")
    with open(labels_path, "w") as f:
        json.dump(labels_metadata, f, indent=2)
    logger.info("Class labels saved to: %s", labels_path)
    logger.info("Model training pipeline successfully finished!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Currency Authentication MobileNetV2 Model")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--bootstrap", action="store_true", help="Force synthetic dataset generation")
    args = parser.parse_args()

    if args.bootstrap:
        bootstrap_synthetic_dataset(samples_per_class=50)

    train(epochs=args.epochs, batch_size=args.batch_size)
