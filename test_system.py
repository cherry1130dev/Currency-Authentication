"""
Automated System Verification Script.
Validates all pipeline stages: Capture, Preprocessing, Feature Extraction,
Hybrid Inference, Voice Feedback, Metal Telemetry, and Dashboard.
"""

import os
import sys
import numpy as np
import cv2

print("=========================================================")
print(" AI SMART CURRENCY AUTHENTICATOR - SYSTEM TEST SUITE")
print("=========================================================\n")

# 1. Config Test
print("[TEST 1/7] Testing config module...")
from config import AppConfig, DEFAULT_CONFIG, DENOMINATIONS
assert len(DENOMINATIONS) in (6, 7), "Denominations list mismatch"
print("  -> Config OK. Active Denominations:", DENOMINATIONS)

# 2. Preprocessor Test
print("\n[TEST 2/7] Testing note detection and perspective warping...")
from preprocess import NotePreprocessor, DetectionResult
preprocessor = NotePreprocessor(DEFAULT_CONFIG)

# Create a test synthetic note image
h, w = 480, 640
test_frame = np.full((h, w, 3), 40, dtype=np.uint8)
# Draw a tilted simulated note rectangle in center
pts = np.array([[120, 150], [520, 130], [510, 330], [110, 350]], dtype=np.int32)
cv2.fillPoly(test_frame, [pts], (140, 140, 130)) # Stone grey (500)
cv2.polylines(test_frame, [pts], True, (60, 60, 60), 3)

det_res = preprocessor.detect_and_warp(test_frame)
assert det_res.warped_image.shape == (DEFAULT_CONFIG.canonical_height, DEFAULT_CONFIG.canonical_width, 3)
print(f"  -> Preprocessing OK. Warped shape: {det_res.warped_image.shape}, Detected: {det_res.is_detected}")

# 3. Features Test
print("\n[TEST 3/7] Testing classical CV security features...")
from features import CurrencyFeatureVerifier, FeatureEvaluation
verifier = CurrencyFeatureVerifier(DEFAULT_CONFIG)
feat_eval = verifier.evaluate_all(det_res.warped_image)
print(f"  -> Features OK: Denomination={feat_eval.predicted_denomination}, Color Score={feat_eval.color_score:.2f}, "
      f"Thread Score={feat_eval.thread_score:.2f}, Sharpness={feat_eval.sharpness_score:.2f}, "
      f"Aggregate={feat_eval.aggregate_score:.2f}")

# 4. Predictor Test
print("\n[TEST 4/7] Testing Hybrid Predictor (MobileNetV2 + Rule-Based Features)...")
from predict import HybridCurrencyPredictor, PredictionResult
predictor = HybridCurrencyPredictor(DEFAULT_CONFIG)
pred_res = predictor.predict(det_res.warped_image)
print(f"  -> Prediction OK: Verdict={pred_res.verdict}, Denomination={pred_res.denomination}, "
      f"Confidence={pred_res.confidence*100:.1f}%, Demo Mode={predictor.is_demo_mode}")

# 5. Metal Detector Test
print("\n[TEST 5/7] Testing Metal Detector Client...")
from metal_detector import MetalDetectorClient
metal = MetalDetectorClient(DEFAULT_CONFIG)
assert metal.is_detected() is False
metal.toggle_mock_metal()
assert metal.is_detected() is True
print("  -> Metal Detector Mock Toggle OK. Detected:", metal.is_detected())
metal.stop()

# 6. Voice Assistant Test
print("\n[TEST 6/7] Testing Voice Assistant (pyttsx3)...")
from voice import VoiceAssistant
voice = VoiceAssistant(DEFAULT_CONFIG)
voice.announce_authentication(pred_res.verdict, pred_res.denomination)
print("  -> Voice enqueued successfully.")
voice.stop()

# 7. Unified Capture Initialization Test
print("\n[TEST 7/7] Testing Unified Video Capture initialization...")
from capture import UnifiedCapture
cap = UnifiedCapture(DEFAULT_CONFIG)
ret, frame = cap.read()
assert frame is not None
print(f"  -> Capture OK. Frame size: {frame.shape}, Connected: {cap.is_connected()}")
cap.release()

print("\n=========================================================")
print(" ALL 7 SYSTEM TESTS PASSED SUCCESSFULLY! ")
print("=========================================================")
