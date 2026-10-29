"""
Hybrid Prediction and Inference Engine.
Combines deep learning (MobileNetV2 CNN probability) with classical
rule-based security feature scores (security thread, watermark, color HSV, intaglio sharpness).
Yields a weighted decision: GENUINE, FAKE, or UNCERTAIN.
"""

import os
import json
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple
import cv2
import numpy as np

import tensorflow as tf

from config import AppConfig, DEFAULT_CONFIG, DENOMINATIONS
from features import CurrencyFeatureVerifier, FeatureEvaluation

logger = logging.getLogger("Predict")


@dataclass
class PredictionResult:
    """Encapsulates the final hybrid verdict and sub-score breakdown."""
    verdict: str                 # "GENUINE", "FAKE", "UNCERTAIN"
    denomination: str            # e.g., "500", "100", "20", "Unknown"
    confidence: float            # 0.0 to 1.0 (Hybrid confidence)
    cnn_confidence: float        # CNN classification probability
    feature_score: float         # Classical CV aggregate score
    thread_status: bool          # Security thread present
    sharpness_status: bool       # Sharpness passes threshold
    watermark_status: bool       # Watermark structure present
    color_score: float           # Color match
    gandhi_status: bool = False  # Mahatma Gandhi portrait verified
    english_numeral: str = ""    # Detected English numeral (e.g., "100")
    hindi_numeral: str = ""      # Detected Hindi numeral (e.g., "१००")
    numeral_status: bool = False # Numeral verified
    details: Dict[str, any] = field(default_factory=dict)

    @property
    def display_label(self) -> str:
        """Formatted display string for UI overlays and dashboard."""
        if self.verdict == "GENUINE":
            return f"GENUINE Rs.{self.denomination} ({self.confidence * 100:.1f}%)"
        elif self.verdict == "FAKE":
            return f"FAKE NOTE DETECTED ({self.confidence * 100:.1f}%)"
        else:
            return f"UNCERTAIN / RE-ALIGN ({self.confidence * 100:.1f}%)"


class HybridCurrencyPredictor:
    """
    Hybrid inference engine combining MobileNetV2 CNN classifier and
    OpenCV classical security feature verifier.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.feature_verifier = CurrencyFeatureVerifier(self.config)

        self.model: Optional[tf.keras.Model] = None
        self.tflite_interpreter: Optional[tf.lite.Interpreter] = None
        self.class_names = [*DENOMINATIONS, "fake"]
        self.is_demo_mode = False

        self._load_model()

    def _load_model(self):
        """Loads trained Keras or TFLite model, falling back to feature-based demo mode."""
        # 1. Try loading TFLite model first if available
        if os.path.exists(self.config.tflite_path):
            try:
                logger.info("Loading TFLite model: %s", self.config.tflite_path)
                self.tflite_interpreter = tf.lite.Interpreter(model_path=self.config.tflite_path)
                self.tflite_interpreter.allocate_tensors()
                self._load_labels()
                logger.info("TFLite model successfully initialized.")
                return
            except Exception as e:
                logger.warning("Failed to load TFLite model: %s. Trying Keras model.", e)

        # 2. Try loading Keras native .keras or .h5 model
        keras_path = getattr(self.config, 'keras_model_path', '')
        if keras_path and os.path.exists(keras_path):
            try:
                logger.info("Loading Keras model: %s", keras_path)
                self.model = tf.keras.models.load_model(keras_path)
                self._load_labels()
                logger.info("Keras model successfully initialized.")
                return
            except Exception as e:
                logger.warning("Failed to load .keras model: %s. Trying .h5 fallback.", e)

        if os.path.exists(self.config.model_path):
            try:
                logger.info("Loading Keras .h5 model: %s", self.config.model_path)
                self.model = tf.keras.models.load_model(self.config.model_path)
                self._load_labels()
                logger.info("Keras model successfully initialized.")
                return
            except Exception as e:
                logger.warning("Failed to load Keras model: %s.", e)

        # 3. Graceful fallback to Feature-Only Demo mode
        self.is_demo_mode = True
        logger.warning(
            "No trained model found at [%s] or [%s].\n"
            "--> Running in FEATURE-BASED DEMO MODE using classical CV rules.\n"
            "--> Run 'python train_model.py' to train and enable CNN hybrid mode.",
            self.config.model_path, self.config.tflite_path
        )

    def _load_labels(self):
        """Loads label index mapping if available."""
        if os.path.exists(self.config.labels_path):
            try:
                with open(self.config.labels_path, "r") as f:
                    data = json.load(f)
                    self.class_names = data.get("class_names", self.class_names)
            except Exception as e:
                logger.warning("Error reading labels.json: %s", e)

    def _predict_cnn(self, warped_bgr: np.ndarray) -> Tuple[str, float, float, Dict[str, float]]:
        """
        Runs neural network inference.
        Returns: (predicted_class_name, class_probability, genuine_score, class_probabilities_dict)
        """
        img_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224)).astype(np.float32)

        if self.tflite_interpreter is not None:
            # TFLite inference
            input_details = self.tflite_interpreter.get_input_details()
            output_details = self.tflite_interpreter.get_output_details()

            input_data = np.expand_dims(img_resized, axis=0)
            self.tflite_interpreter.set_tensor(input_details[0]['index'], input_data)
            self.tflite_interpreter.invoke()
            preds = self.tflite_interpreter.get_tensor(output_details[0]['index'])[0]
        elif self.model is not None:
            # Keras inference
            input_data = np.expand_dims(img_resized, axis=0)
            preds = self.model(input_data, training=False).numpy()[0]
        else:
            return "unknown", 0.0, 0.5, {}

        top_idx = int(np.argmax(preds))
        top_class = self.class_names[top_idx] if top_idx < len(self.class_names) else "unknown"
        top_prob = float(preds[top_idx])

        # Dictionary of class probabilities
        probs_dict = {self.class_names[i]: float(preds[i]) for i in range(min(len(self.class_names), len(preds)))}

        # Calculate probability that the note is genuine (1.0 - fake_probability)
        fake_prob = probs_dict.get("fake", 0.0)
        genuine_prob = 1.0 - fake_prob

        return top_class, top_prob, genuine_prob, probs_dict

    def predict(self, warped_bgr: np.ndarray) -> PredictionResult:
        """
        Performs hybrid classification:
          1. Evaluates classical CV security features (thread, watermark, color, sharpness).
          2. Evaluates CNN classifier (MobileNetV2).
          3. Computes weighted confidence and decides final verdict.
        """
        # 1. Classical feature check
        feat_res: FeatureEvaluation = self.feature_verifier.evaluate_all(warped_bgr)
        color_scores = feat_res.details.get("denomination_scores", {})
        feat_denom = feat_res.predicted_denomination

        # 2. CNN inference (or demo fallback)
        if not self.is_demo_mode and (self.model is not None or self.tflite_interpreter is not None):
            cnn_class, cnn_prob, cnn_genuine_score, cnn_probs = self._predict_cnn(warped_bgr)

            # Optical color + English Numeral + Hindi Numeral + CNN weighted consensus
            denom_consensus = {}
            for d in DENOMINATIONS:
                p_cnn = cnn_probs.get(d, 0.0)
                s_col = color_scores.get(d, 0.0)
                n_boost = 0.0
                if feat_res.english_numeral == d and feat_res.english_numeral_conf >= 0.38:
                    n_boost += 0.35
                if feat_res.hindi_numeral == d and feat_res.hindi_numeral_conf >= 0.38:
                    n_boost += 0.25

                denom_consensus[d] = float((0.20 * p_cnn) + (0.45 * s_col) + n_boost)

            best_denom = max(denom_consensus, key=denom_consensus.get)
            predicted_denom = best_denom
        else:
            # Demo mode: Feature-based decisions
            cnn_class = feat_res.predicted_denomination
            cnn_prob = feat_res.denomination_confidence
            cnn_genuine_score = feat_res.aggregate_score
            predicted_denom = feat_res.predicted_denomination

        # 3. Weighted Hybrid Calculation
        w_cnn = self.config.cnn_weight if not self.is_demo_mode else 0.0
        w_feat = self.config.feature_weight if not self.is_demo_mode else 1.0

        hybrid_score = (w_cnn * cnn_genuine_score) + (w_feat * feat_res.aggregate_score)
        hybrid_score = float(np.clip(hybrid_score, 0.0, 1.0))

        # Check critical pass flags
        thread_ok = feat_res.thread_detected
        sharp_ok = feat_res.sharpness_score >= 0.38
        watermark_ok = feat_res.watermark_detected or feat_res.watermark_score >= 0.35
        color_ok = feat_res.color_score >= 0.35
        gandhi_ok = feat_res.gandhi_detected
        numeral_ok = (feat_res.english_numeral_conf >= 0.38 or feat_res.hindi_numeral_conf >= 0.38)

        # 4. Final Verdict Resolution
        if cnn_class == "fake" and cnn_prob > 0.70:
            verdict = "FAKE"
            final_conf = cnn_prob
        elif hybrid_score >= self.config.genuine_threshold:
            # Genuine threshold met
            if thread_ok or color_ok or gandhi_ok or numeral_ok:
                verdict = "GENUINE"
                final_conf = hybrid_score
            else:
                verdict = "UNCERTAIN"
                final_conf = hybrid_score
        elif hybrid_score <= self.config.fake_threshold:
            verdict = "FAKE"
            final_conf = 1.0 - hybrid_score
        else:
            verdict = "UNCERTAIN"
            final_conf = hybrid_score

        return PredictionResult(
            verdict=verdict,
            denomination=predicted_denom,
            confidence=final_conf,
            cnn_confidence=cnn_prob,
            feature_score=feat_res.aggregate_score,
            thread_status=thread_ok,
            sharpness_status=sharp_ok,
            watermark_status=watermark_ok,
            color_score=feat_res.color_score,
            gandhi_status=gandhi_ok,
            english_numeral=feat_res.english_numeral,
            hindi_numeral=feat_res.hindi_numeral,
            numeral_status=numeral_ok,
            details={
                "cnn_class": cnn_class,
                "cnn_genuine_score": cnn_genuine_score,
                "is_demo_mode": self.is_demo_mode,
                "feature_details": feat_res.details,
            }
        )
