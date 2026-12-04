"""
Test Binary Currency Classifier (Genuine vs Fake)
Evaluates sample images using the trained MobileNetV2 binary model.
"""

import os
import glob
import json
import argparse
import cv2
import numpy as np

# Force CPU execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tensorflow as tf

def test_binary_classifier(test_dir="test_images", model_path="models/currency_binary_mobilenetv2.keras"):
    if not os.path.exists(model_path):
        print(f"[ERROR] Trained model not found at: {model_path}")
        print("Please run 'train_binary.py' or 'run_binary_training.bat' first.")
        return

    labels_path = "models/binary_labels.json"
    with open(labels_path, "r") as f:
        labels = json.load(f)

    print(f"\n[INIT] Loading Binary MobileNetV2 Model: {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print("[INIT] Model loaded successfully!\n")

    test_files = sorted(glob.glob(os.path.join(test_dir, "*.jpg")))
    if not test_files:
        print(f"[WARN] No test images found in: {test_dir}")
        return

    print("=" * 60)
    print(f"{'IMAGE FILE':<26} | {'PREDICTED':<10} | {'CONFIDENCE':<10}")
    print("=" * 60)

    genuine_count = 0
    fake_count = 0

    for path in test_files:
        fname = os.path.basename(path)
        img = cv2.imread(path)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
        inp = np.expand_dims(img_resized, axis=0)

        preds = model.predict(inp, verbose=0)[0]
        class_idx = int(np.argmax(preds))
        label_name = labels.get(str(class_idx), f"Class_{class_idx}")
        conf = float(preds[class_idx]) * 100.0

        if label_name.lower() == "genuine":
            genuine_count += 1
        else:
            fake_count += 1

        print(f"{fname:<26} | {label_name.upper():<10} | {conf:6.2f}%")

    print("=" * 60)
    print(f"Summary: Total Tested: {len(test_files)} | Genuine: {genuine_count} | Fake: {fake_count}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="test_images", help="Directory of test images")
    parser.add_argument("--model", default="models/currency_binary_mobilenetv2.keras", help="Path to binary model")
    args = parser.parse_args()
    test_binary_classifier(test_dir=args.dir, model_path=args.model)
