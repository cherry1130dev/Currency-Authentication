"""
Test Image Evaluation Tool for AI Currency Authenticator.
Evaluates single images or batch folders, running hybrid MobileNetV2 CNN
and classical OpenCV security feature verifications.

Usage:
    # Test all images in test_images/ folder:
    python test_image.py

    # Test a specific image:
    python test_image.py --image test_images/sample_500_rupees.jpg

    # Show OpenCV display windows during testing:
    python test_image.py --show
"""

import os
import sys
import glob
import argparse
import logging
from typing import List, Tuple
import cv2
import numpy as np

from config import DEFAULT_CONFIG, AppConfig
from predict import HybridCurrencyPredictor, PredictionResult
from preprocess import NotePreprocessor

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TestImage")


def annotate_test_image(image: np.ndarray, pred: PredictionResult, filename: str) -> np.ndarray:
    """
    Renders an informative HUD overlay on the test image showing
    the verdict banner and individual security feature pass/fail badges.
    """
    canvas = image.copy()
    h, w = canvas.shape[:2]

    # If image is small, pad canvas to allow readable HUD badges
    if h < 420 or w < 640:
        target_w = max(w, 720)
        target_h = max(h + 160, 480)
        padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        padded[:] = (18, 20, 24)  # dark background
        # center original image in upper portion
        x_off = (target_w - w) // 2
        y_off = 70
        padded[y_off:y_off+h, x_off:x_off+w] = canvas
        canvas = padded
        h, w = canvas.shape[:2]

    # 1. Top Banner
    banner_h = 60
    if pred.verdict == "GENUINE":
        banner_color = (0, 150, 40)
        title_text = f"GENUINE NOTE VERIFIED - Rs.{pred.denomination}"
    elif pred.verdict == "FAKE":
        banner_color = (30, 30, 200)
        title_text = "COUNTERFEIT / FAKE NOTE DETECTED"
    else:
        banner_color = (0, 165, 230)
        title_text = "UNCERTAIN / VERIFICATION INCONCLUSIVE"

    cv2.rectangle(canvas, (0, 0), (w, banner_h), banner_color, -1)
    cv2.putText(canvas, title_text, (16, 32), cv2.FONT_HERSHEY_DUPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Confidence: {pred.confidence*100:.1f}%  |  File: {filename}",
                (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1, cv2.LINE_AA)

    # 2. Bottom Checklist Overlay
    chk_w, chk_h = 360, 150
    chk_x = 16
    chk_y = h - chk_h - 16

    chk_sub = canvas[chk_y:chk_y+chk_h, chk_x:chk_x+chk_w]
    if chk_sub.shape[0] == chk_h and chk_sub.shape[1] == chk_w:
        chk_overlay = chk_sub.copy()
        cv2.rectangle(chk_overlay, (0, 0), (chk_w, chk_h), (10, 12, 16), -1)
        cv2.addWeighted(chk_overlay, 0.88, chk_sub, 0.12, 0, chk_sub)
        cv2.rectangle(canvas, (chk_x, chk_y), (chk_x + chk_w, chk_y + chk_h), (60, 70, 85), 1)

        cv2.putText(canvas, "SECURITY FEATURE BREAKDOWN", (chk_x + 10, chk_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 230), 1, cv2.LINE_AA)

        def draw_item(label: str, passed: bool, y_off: int):
            icon = "[PASS]" if passed else "[FAIL]"
            col = (0, 230, 80) if passed else (50, 50, 230)
            cv2.putText(canvas, label, (chk_x + 12, chk_y + y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)
            cv2.putText(canvas, icon, (chk_x + 280, chk_y + y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

        draw_item("Gandhi Portrait (Intaglio)", pred.gandhi_status, 44)
        draw_item(f"Numeral ({pred.english_numeral or pred.denomination})",
                  pred.numeral_status or bool(pred.denomination), 68)
        draw_item("Security Thread (Hough)", pred.thread_status, 92)
        draw_item("Detail Sharpness (Intaglio)", pred.sharpness_status, 116)
        draw_item(f"Color Match ({pred.color_score*100:.0f}%)", pred.color_score >= 0.35, 140)

    # 3. Model score badge (Bottom Right)
    bdg_w, bdg_h = 240, 75
    bdg_x = w - bdg_w - 16
    bdg_y = h - bdg_h - 16
    b_sub = canvas[bdg_y:bdg_y+bdg_h, bdg_x:bdg_x+bdg_w]
    if b_sub.shape[0] == bdg_h and b_sub.shape[1] == bdg_w:
        b_overlay = b_sub.copy()
        cv2.rectangle(b_overlay, (0, 0), (bdg_w, bdg_h), (12, 16, 24), -1)
        cv2.addWeighted(b_overlay, 0.90, b_sub, 0.10, 0, b_sub)
        cv2.rectangle(canvas, (bdg_x, bdg_y), (bdg_x + bdg_w, bdg_y + bdg_h), (0, 180, 230), 1)

        cv2.putText(canvas, "AI DECISION ENGINE", (bdg_x + 10, bdg_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"CNN Score:     {pred.cnn_confidence*100:.1f}%", (bdg_x + 10, bdg_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 210, 230), 1)
        cv2.putText(canvas, f"Feature Score: {pred.feature_score*100:.1f}%", (bdg_x + 10, bdg_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 210, 230), 1)

    return canvas


def evaluate_image(image_path: str, predictor: HybridCurrencyPredictor, preprocessor: NotePreprocessor,
                   save_dir: str = "", show_window: bool = False) -> PredictionResult:
    """
    Evaluates a single currency image and optionally saves and displays annotations.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image file: {image_path}")

    filename = os.path.basename(image_path)

    # If the image looks like an uncropped camera frame, detect note contour
    h, w = img.shape[:2]
    aspect = w / (h + 1e-5)
    # Target canonical banknote ratio is ~2.1 (e.g. 600x280)
    if aspect < 1.6 or aspect > 2.7 or w > 1200:
        det = preprocessor.detect_and_warp(img)
        note_crop = det.warped_image if det.is_detected else cv2.resize(img, (600, 280))
    else:
        # Image is already a tight rectified banknote crop
        note_crop = cv2.resize(img, (600, 280))

    # Run hybrid prediction
    pred = predictor.predict(note_crop)

    # Generate annotated visualization
    annotated = annotate_test_image(img, pred, filename)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, f"result_{filename}")
        cv2.imwrite(out_path, annotated)

    if show_window:
        win_title = f"Test Result: {filename}"
        cv2.imshow(win_title, annotated)
        cv2.waitKey(0)
        cv2.destroyWindow(win_title)

    return pred


def run_tests(target_path: str, show: bool = False):
    """
    Runs evaluations across a single file or a directory of test images.
    """
    print("\n" + "=" * 80)
    print("        AI SMART CURRENCY AUTHENTICATOR - TEST IMAGE SUITE")
    print("=" * 80)

    # Initialize predictor
    print("[INIT] Loading MobileNetV2 AI Model and Security Feature Verifier...")
    config = DEFAULT_CONFIG
    preprocessor = NotePreprocessor(config)
    predictor = HybridCurrencyPredictor(config)
    print("[INIT] Engine loaded successfully!\n")

    # Determine files to process
    if os.path.isfile(target_path):
        files = [target_path]
        output_dir = os.path.join(os.path.dirname(target_path), "output")
    elif os.path.isdir(target_path):
        exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(target_path, ext)))
        output_dir = os.path.join(target_path, "output")
    else:
        print(f"[ERROR] Target path does not exist: {target_path}")
        return

    if not files:
        print(f"[WARN] No image files found in: {target_path}")
        return

    files.sort()
    os.makedirs(output_dir, exist_ok=True)

    header = f"{'FILENAME':<26} | {'VERDICT':<9} | {'DENOM':<6} | {'CONF':<7} | {'THREAD':<6} | {'SHARP':<6} | {'WATERMARK':<9} | {'COLOR':<6}"
    sep = "-" * len(header)
    print(header)
    print(sep)

    passed_count = 0
    fake_count = 0
    uncertain_count = 0

    for f in files:
        fname = os.path.basename(f)
        try:
            pred = evaluate_image(f, predictor, preprocessor, save_dir=output_dir, show_window=show)
            if pred.verdict == "GENUINE":
                passed_count += 1
            elif pred.verdict == "FAKE":
                fake_count += 1
            else:
                uncertain_count += 1

            th_str = "PASS" if pred.thread_status else "FAIL"
            sh_str = "PASS" if pred.sharpness_status else "FAIL"
            wm_str = "PASS" if pred.watermark_status else "FAIL"
            col_str = f"{pred.color_score*100:.0f}%"

            row = f"{fname:<26} | {pred.verdict:<9} | Rs.{pred.denomination:<3} | {pred.confidence*100:>5.1f}% | {th_str:<6} | {sh_str:<6} | {wm_str:<9} | {col_str:<6}"
            print(row)
        except Exception as e:
            print(f"{fname:<26} | ERROR: {e}")

    print(sep)
    print(f"\n[SUMMARY] Total Tested: {len(files)} | Genuine: {passed_count} | Fake: {fake_count} | Uncertain: {uncertain_count}")
    print(f"[OUTPUT]  Annotated images saved to: {output_dir}\n")


def main():
    parser = argparse.ArgumentParser(description="Test Image Suite for Currency Authenticator")
    parser.add_argument("--image", default="", help="Path to single image file to evaluate")
    parser.add_argument("--dir", default="test_images", help="Directory of test images (default: 'test_images')")
    parser.add_argument("--show", action="store_true", help="Display visual window for each tested image")
    args = parser.parse_args()

    target = args.image if args.image else args.dir
    run_tests(target, show=args.show)


if __name__ == "__main__":
    main()
