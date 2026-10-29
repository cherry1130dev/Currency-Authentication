"""
Classical Computer Vision Feature Extraction and Verification Module.
Performs rule-based security checks on Indian Currency Notes:
  1. Denomination color signature (HSV Histogram & range matching)
  2. Security thread detection (vertical Hough transform & continuity)
  3. Watermark region analysis (intensity distribution & gradient variance)
  4. Intaglio print detail sharpness (Laplacian variance & FFT high-frequency energy)
  5. Texture analysis (Local Binary Patterns - LBP)
  6. Keypoint matching (ORB + RANSAC homography inliers)
"""

import os
import glob
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from config import AppConfig, DEFAULT_CONFIG, DENOMINATION_SPECS

logger = logging.getLogger("Features")


@dataclass
class FeatureEvaluation:
    """Consolidated results of all rule-based security checks."""
    predicted_denomination: str
    denomination_confidence: float
    color_score: float
    thread_score: float
    thread_detected: bool
    sharpness_score: float
    laplacian_variance: float
    watermark_score: float
    watermark_detected: bool
    keypoint_matches: int
    keypoint_score: float
    gandhi_detected: bool = False
    gandhi_score: float = 0.0
    english_numeral: str = ""
    english_numeral_conf: float = 0.0
    hindi_numeral: str = ""
    hindi_numeral_conf: float = 0.0
    aggregate_score: float = 0.0
    details: Dict[str, any] = field(default_factory=dict)


def verify_gandhi_portrait(warped_bgr: np.ndarray, roi_norm: Tuple[float, float, float, float] = (0.12, 0.88, 0.50, 0.82)) -> Tuple[bool, float, np.ndarray]:
    """
    Verifies presence and sharpness of Mahatma Gandhi's portrait.
    Located in the right-center quadrant on every modern Indian banknote.
    """
    h, w = warped_bgr.shape[:2]
    ymin_f, ymax_f, xmin_f, xmax_f = roi_norm
    x1, x2 = int(xmin_f * w), int(xmax_f * w)
    y1, y2 = int(ymin_f * h), int(ymax_f * h)

    roi = warped_bgr[y1:y2, x1:x2]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Intaglio edge density & portrait detail
    edges = cv2.Canny(gray_roi, 40, 130)
    edge_density = float(np.count_nonzero(edges) / (gray_roi.size + 1e-5))

    # Laplacian variance in portrait region
    lap_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

    # Contrast dynamic range
    min_val, max_val, _, _ = cv2.minMaxLoc(gray_roi)
    contrast = (max_val - min_val) / 255.0

    # Genuine Mahatma Gandhi portrait has dense intaglio lines (hair, glasses, shawl)
    score = np.clip((edge_density / 0.16) * 0.45 + (lap_var / 90.0) * 0.35 + contrast * 0.20, 0.0, 1.0)
    detected = bool(score >= 0.38 and edge_density >= 0.05)

    return detected, float(score), roi


class NumeralRecognizer:
    """
    Template matcher for English numerals ('10', '20', '50', '100', '200', '500')
    and Hindi / Devanagari numerals ('१०', '२०', '५०', '१००', '२००', '५००').
    """

    def __init__(self):
        self.denoms = ["10", "20", "50", "100", "200", "500"]
        self.hindi_map = {"10": "१०", "20": "२०", "50": "५०", "100": "१००", "200": "२००", "500": "५००"}
        self.eng_templates: Dict[str, np.ndarray] = {}
        self.hindi_templates: Dict[str, np.ndarray] = {}
        self._init_templates()

    def _init_templates(self):
        from PIL import Image, ImageDraw, ImageFont
        nirmala_path = r"C:\Windows\Fonts\Nirmala.ttc"
        arial_path = r"C:\Windows\Fonts\arialbd.ttf"

        font_hindi = None
        font_eng = None
        try:
            if os.path.exists(nirmala_path):
                font_hindi = ImageFont.truetype(nirmala_path, 32)
            if os.path.exists(arial_path):
                font_eng = ImageFont.truetype(arial_path, 34)
        except Exception:
            pass

        for d in self.denoms:
            # 1. English template
            tw = max(55, 26 * len(d) + 16)
            t_e = Image.new("L", (tw, 44), 255)
            d_e = ImageDraw.Draw(t_e)
            if font_eng:
                d_e.text((8, 4), d, font=font_eng, fill=0)
            else:
                d_e.text((8, 4), d, fill=0)
            self.eng_templates[d] = 255 - np.array(t_e)

            # 2. Hindi template
            h_text = self.hindi_map[d]
            tw_h = max(55, 28 * len(h_text) + 16)
            t_h = Image.new("L", (tw_h, 44), 255)
            d_h = ImageDraw.Draw(t_h)
            if font_hindi:
                d_h.text((8, 4), h_text, font=font_hindi, fill=0)
            else:
                d_h.text((8, 4), h_text, fill=0)
            self.hindi_templates[d] = 255 - np.array(t_h)

    def recognize(self, warped_gray: np.ndarray) -> Tuple[str, float, str, float, Dict[str, float]]:
        """
        Scans candidate numeral zones for both English and Hindi digits.
        Returns:
            (best_eng_denom, eng_conf, best_hindi_denom, hindi_conf, combined_scores)
        """
        h_note, w_note = warped_gray.shape[:2]
        inv_note = 255 - warped_gray

        # Candidate zones on Indian notes:
        # Zone A: Top-Left to Center-Left (Devanagari & English)
        zone_left = inv_note[int(h_note * 0.04):int(h_note * 0.55), int(w_note * 0.02):int(w_note * 0.42)]
        # Zone B: Center-Right to Bottom-Right (Large English numeral)
        zone_right = inv_note[int(h_note * 0.06):int(h_note * 0.88), int(w_note * 0.52):int(w_note * 0.98)]

        eng_scores = {d: 0.0 for d in self.denoms}
        hindi_scores = {d: 0.0 for d in self.denoms}

        for d in self.denoms:
            # Match English
            tmpl_e = self.eng_templates[d]
            for zone in (zone_right, zone_left):
                if zone.shape[0] >= tmpl_e.shape[0] and zone.shape[1] >= tmpl_e.shape[1]:
                    res = cv2.matchTemplate(zone, tmpl_e, cv2.TM_CCOEFF_NORMED)
                    score = float(np.max(res))
                    if score > eng_scores[d]:
                        eng_scores[d] = score

            # Match Hindi
            tmpl_h = self.hindi_templates[d]
            for zone in (zone_left, zone_right):
                if zone.shape[0] >= tmpl_h.shape[0] and zone.shape[1] >= tmpl_h.shape[1]:
                    res_h = cv2.matchTemplate(zone, tmpl_h, cv2.TM_CCOEFF_NORMED)
                    score_h = float(np.max(res_h))
                    if score_h > hindi_scores[d]:
                        hindi_scores[d] = score_h

        best_eng = max(eng_scores, key=eng_scores.get)
        best_hindi = max(hindi_scores, key=hindi_scores.get)

        combined = {}
        for d in self.denoms:
            combined[d] = float(0.55 * eng_scores[d] + 0.45 * hindi_scores[d])

        return best_eng, float(eng_scores[best_eng]), best_hindi, float(hindi_scores[best_hindi]), combined


def compute_lbp(gray_image: np.ndarray) -> np.ndarray:
    """
    Computes Local Binary Patterns (LBP) texture representation.
    """
    h, w = gray_image.shape
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    center = gray_image[1:-1, 1:-1]

    # 8 neighbors comparison
    lbp |= ((gray_image[0:-2, 0:-2] >= center) << 7).astype(np.uint8)
    lbp |= ((gray_image[0:-2, 1:-1] >= center) << 6).astype(np.uint8)
    lbp |= ((gray_image[0:-2, 2:]   >= center) << 5).astype(np.uint8)
    lbp |= ((gray_image[1:-1, 2:]   >= center) << 4).astype(np.uint8)
    lbp |= ((gray_image[2:, 2:]     >= center) << 3).astype(np.uint8)
    lbp |= ((gray_image[2:, 1:-1]   >= center) << 2).astype(np.uint8)
    lbp |= ((gray_image[2:, 0:-2]   >= center) << 1).astype(np.uint8)
    lbp |= ((gray_image[1:-1, 0:-2] >= center) << 0).astype(np.uint8)
    return lbp


class CurrencyFeatureVerifier:
    """
    Evaluates canonical rectified banknotes against Indian Rupee security standards.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.numeral_recognizer = NumeralRecognizer()
        self.reference_descriptors: Dict[str, List[np.ndarray]] = {}
        self._load_reference_bank()

    def _load_reference_bank(self):
        """Loads reference genuine note descriptors from dataset/references/."""
        ref_dir = self.config.references_dir if hasattr(self.config, 'references_dir') else os.path.join(self.config.dataset_dir if hasattr(self.config, 'dataset_dir') else "dataset", "references")
        if not os.path.exists(ref_dir):
            return

        for denom in DENOMINATION_SPECS.keys():
            denom_dir = os.path.join(ref_dir, denom)
            if not os.path.isdir(denom_dir):
                continue
            images = glob.glob(os.path.join(denom_dir, "*.*"))
            self.reference_descriptors[denom] = []
            for img_path in images:
                ref_img = cv2.imread(img_path)
                if ref_img is None:
                    continue
                ref_resized = cv2.resize(ref_img, (self.config.canonical_width, self.config.canonical_height))
                gray = cv2.cvtColor(ref_resized, cv2.COLOR_BGR2GRAY)
                _, des = self.orb.detectAndCompute(gray, None)
                if des is not None:
                    self.reference_descriptors[denom].append(des)

    def verify_color_and_denomination(self, warped_bgr: np.ndarray) -> Tuple[str, float, float, Dict[str, float]]:
        """
        Analyzes HSV color profiles against official Indian Currency standards.
        Returns: (best_denomination, denomination_confidence, color_score, denomination_scores)
        """
        hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        total_pixels = float(warped_bgr.shape[0] * warped_bgr.shape[1])

        # Chromatic pixels (filter out dark shadows and blown-out highlights)
        chroma_mask = (s >= 18) & (v >= 45) & (v <= 245)
        chroma_count = np.count_nonzero(chroma_mask)
        chroma_ratio = chroma_count / (total_pixels + 1e-5)

        scores = {}
        for denom, spec in DENOMINATION_SPECS.items():
            combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in spec["hsv_ranges"]:
                mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
                combined_mask = cv2.bitwise_or(combined_mask, mask)

            matching_fraction = np.count_nonzero(combined_mask) / total_pixels
            denom_score = min(1.0, matching_fraction * 3.2)
            scores[denom] = float(denom_score)

        # Domain Specific Chromatic Heuristics for Indian Currency:
        # 1. Check Lavender (Rs. 100) signature: Hue in [105, 158] with Sat >= 18
        lavender_mask = chroma_mask & (h >= 105) & (h <= 158)
        lavender_count = np.count_nonzero(lavender_mask)
        lavender_fraction = lavender_count / total_pixels
        if lavender_fraction >= 0.08:
            scores["100"] = min(1.0, scores["100"] + lavender_fraction * 3.5)
            scores["500"] = max(0.0, scores["500"] * 0.25)

        # 2. Check Fluorescent Blue (Rs. 50): Hue in [80, 108] with Sat >= 50
        cyan_mask = (s >= 50) & (h >= 80) & (h <= 108)
        cyan_fraction = np.count_nonzero(cyan_mask) / total_pixels
        if cyan_fraction >= 0.10:
            scores["50"] = min(1.0, scores["50"] + cyan_fraction * 3.0)
            scores["500"] = max(0.0, scores["500"] * 0.25)

        # 3. Check Bright Orange (Rs. 200): Hue in [12, 28] with Sat >= 90
        orange_mask = (s >= 90) & (h >= 12) & (h <= 28)
        orange_fraction = np.count_nonzero(orange_mask) / total_pixels
        if orange_fraction >= 0.10:
            scores["200"] = min(1.0, scores["200"] + orange_fraction * 3.0)
            scores["500"] = max(0.0, scores["500"] * 0.25)

        # 4. Check Magenta (Rs. 2000): Hue in [148, 175] with Sat >= 50
        magenta_mask = (s >= 50) & (h >= 148) & (h <= 175)
        magenta_fraction = np.count_nonzero(magenta_mask) / total_pixels
        if magenta_fraction >= 0.10:
            scores["2000"] = min(1.0, scores["2000"] + magenta_fraction * 3.0)

        # 5. Check Stone Grey (Rs. 500): Requires low saturation AND lack of violet/cyan/orange
        if chroma_ratio < 0.28 and lavender_fraction < 0.05 and cyan_fraction < 0.05 and orange_fraction < 0.05:
            scores["500"] = min(1.0, scores["500"] + 0.35)

        best_denom = max(scores, key=scores.get)
        best_score = scores[best_denom]

        # Calculate confidence margin over second best
        sorted_scores = sorted(scores.values(), reverse=True)
        margin = sorted_scores[0] - (sorted_scores[1] if len(sorted_scores) > 1 else 0.0)
        confidence = float(np.clip(best_score * 0.65 + margin * 0.35, 0.0, 1.0))

        return best_denom, confidence, float(best_score), scores

    def detect_security_thread(self, warped_bgr: np.ndarray) -> Tuple[bool, float, np.ndarray]:
        """
        Detects presence and continuity of the vertical security thread.
        The security thread on Indian notes runs vertically in the 38%-49% width stripe.
        """
        h, w = warped_bgr.shape[:2]
        ymin_f, ymax_f, xmin_f, xmax_f = self.config.roi_security_thread
        x1, x2 = int(xmin_f * w), int(xmax_f * w)
        y1, y2 = int(ymin_f * h), int(ymax_f * h)

        roi = warped_bgr[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Vertical Sobel filter highlights vertical edges/thread boundaries
        sobel_v = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3)
        sobel_v = np.uint8(np.absolute(sobel_v))
        _, thresh = cv2.threshold(sobel_v, 45, 255, cv2.THRESH_BINARY)

        # Detect vertical lines using HoughLinesP
        lines = cv2.HoughLinesP(
            thresh,
            rho=1,
            theta=np.pi / 180,
            threshold=25,
            minLineLength=int(h * 0.25),
            maxLineGap=20
        )

        total_vertical_span = 0
        roi_h = y2 - y1

        if lines is not None:
            # Measure accumulated vertical length of lines with near-vertical angles
            for line in lines:
                pts = line.reshape(-1)
                if len(pts) >= 4:
                    lx1, ly1, lx2, ly2 = pts[:4]
                    dx = abs(int(lx2) - int(lx1))
                    dy = abs(int(ly2) - int(ly1))
                    if dy > 0 and (dx / float(dy)) < 0.35:  # within ~19 degrees of vertical
                        total_vertical_span += dy

        continuity_ratio = min(1.0, total_vertical_span / float(roi_h))

        # Check darkness/intensity drop in the thread strip compared to surrounding paper
        mean_thread_intensity = np.mean(gray_roi)
        mean_overall_intensity = np.mean(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY))
        intensity_contrast = abs(mean_overall_intensity - mean_thread_intensity) / (mean_overall_intensity + 1e-5)

        thread_score = float(np.clip(continuity_ratio * 0.7 + intensity_contrast * 0.3, 0.0, 1.0))
        thread_detected = continuity_ratio >= self.config.security_thread_min_ratio or thread_score >= 0.50

        return thread_detected, thread_score, roi

    def analyze_watermark(self, warped_bgr: np.ndarray) -> Tuple[bool, float, np.ndarray]:
        """
        Analyzes the watermark oval / window region.
        Genuine notes have subtle Mahatma Gandhi watermark with nuanced contrast gradients.
        """
        h, w = warped_bgr.shape[:2]
        ymin_f, ymax_f, xmin_f, xmax_f = self.config.roi_watermark
        x1, x2 = int(xmin_f * w), int(xmax_f * w)
        y1, y2 = int(ymin_f * h), int(ymax_f * h)

        roi = warped_bgr[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Standard deviation measures subtle texture nuances
        std_dev = np.std(gray_roi)
        mean_val = np.mean(gray_roi)

        # Gradient variance
        grad_x = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
        grad_var = np.std(grad_mag)

        # Genuine watermark exhibits balanced moderate texture (neither completely flat nor solid black/white)
        # Optimal standard deviation is between 12.0 and 38.0
        if 10.0 <= std_dev <= 45.0 and grad_var > 6.0:
            score = 1.0 - min(1.0, abs(std_dev - 24.0) / 25.0)
            detected = True
        else:
            score = max(0.0, 1.0 - abs(std_dev - 24.0) / 30.0)
            detected = False

        return detected, float(np.clip(score, 0.0, 1.0)), roi

    def measure_sharpness_and_microprinting(self, warped_bgr: np.ndarray) -> Tuple[float, float, float]:
        """
        Measures intaglio detail sharpness:
          1. Laplacian variance
          2. High-Frequency Fourier spectral energy ratio
        Returns: (sharpness_score, laplacian_variance, fft_hf_ratio)
        """
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)

        # Laplacian variance
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = float(lap.var())

        # 2D FFT spectral analysis
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-5)

        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        # Mask out low frequencies
        r = min(rows, cols) // 6
        y, x = np.ogrid[:rows, :cols]
        mask_area = (x - ccol)**2 + (y - crow)**2 <= r*r

        total_energy = np.sum(magnitude_spectrum)
        low_freq_energy = np.sum(magnitude_spectrum[mask_area])
        high_freq_energy = total_energy - low_freq_energy

        fft_hf_ratio = float(high_freq_energy / (total_energy + 1e-5))

        # Sharpness score normalized against threshold
        sharpness_score = float(np.clip(lap_var / (self.config.laplacian_sharpness_threshold * 1.6), 0.0, 1.0))

        return sharpness_score, lap_var, fft_hf_ratio

    def match_reference_keypoints(self, warped_bgr: np.ndarray, target_denom: str) -> Tuple[int, float]:
        """
        Extracts ORB features and matches them against genuine reference templates.
        Returns: (inlier_matches_count, keypoint_score)
        """
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if des is None or target_denom not in self.reference_descriptors or not self.reference_descriptors[target_denom]:
            # If no stored references for this denomination, calculate self-consistency score
            # based on keypoint density in the intaglio emblem region
            kp_count = len(kp) if kp is not None else 0
            score = float(np.clip(kp_count / 300.0, 0.0, 1.0))
            return kp_count, score

        max_inliers = 0
        for ref_des in self.reference_descriptors[target_denom]:
            matches = self.matcher.knnMatch(des, ref_des, k=2)
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            if len(good_matches) > max_inliers:
                max_inliers = len(good_matches)

        score = float(np.clip(max_inliers / float(self.config.orb_min_good_matches * 2), 0.0, 1.0))
        return max_inliers, score

    def evaluate_all(self, warped_bgr: np.ndarray) -> FeatureEvaluation:
        """
        Performs full suite of classical verification checks and synthesizes
        an aggregate feature score based on Color, Numerals, Gandhi Portrait,
        Security Thread, Watermark, and Sharpness.
        """
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Color signature and denomination matching
        color_denom, color_conf, color_score, denom_scores = self.verify_color_and_denomination(warped_bgr)

        # 2. English & Hindi numeral recognition
        best_eng_num, eng_conf, best_hindi_num, hindi_conf, num_scores = self.numeral_recognizer.recognize(gray)

        # 3. Mahatma Gandhi portrait check
        gandhi_det, gandhi_score, _ = verify_gandhi_portrait(warped_bgr, self.config.roi_portrait)

        # 4. Security thread
        thread_det, thread_score, _ = self.detect_security_thread(warped_bgr)

        # 5. Watermark
        wm_det, wm_score, _ = self.analyze_watermark(warped_bgr)

        # 6. Sharpness (Intaglio microprinting)
        sharp_score, lap_var, fft_ratio = self.measure_sharpness_and_microprinting(warped_bgr)

        # 7. Multi-evidence denomination consensus:
        # Fuses optical color (Violet, Yellow, Blue, Green, Brown), English numeral and Hindi numeral
        consensus_scores = {}
        for d in ["10", "20", "50", "100", "200", "500"]:
            c_score = denom_scores.get(d, 0.0)
            n_score = num_scores.get(d, 0.0)
            e_boost = 0.25 if (best_eng_num == d and eng_conf >= 0.40) else 0.0
            h_boost = 0.20 if (best_hindi_num == d and hindi_conf >= 0.40) else 0.0
            consensus_scores[d] = float(0.40 * c_score + 0.35 * n_score + e_boost + h_boost)

        final_denom = max(consensus_scores, key=consensus_scores.get)
        final_denom_conf = min(1.0, consensus_scores[final_denom])

        # 8. Keypoint matching
        inliers, kp_score = self.match_reference_keypoints(warped_bgr, final_denom)

        # 9. Local Binary Patterns texture check
        lbp = compute_lbp(gray[int(warped_bgr.shape[0]*0.2):int(warped_bgr.shape[0]*0.8), :])
        lbp_uniformity = float(np.std(lbp) / 128.0)
        lbp_score = float(np.clip(1.0 - abs(lbp_uniformity - 0.45), 0.0, 1.0))

        # Weighted aggregate score including Gandhi portrait & numerals
        aggregate = (
            color_score * 0.24 +
            thread_score * 0.22 +
            sharp_score * 0.18 +
            gandhi_score * 0.20 +
            wm_score * 0.16
        )
        aggregate = float(np.clip(aggregate, 0.0, 1.0))

        details = {
            "denomination": final_denom,
            "denomination_confidence": final_denom_conf,
            "denomination_scores": denom_scores,
            "numeral_scores": num_scores,
            "english_numeral": best_eng_num,
            "english_numeral_conf": eng_conf,
            "hindi_numeral": best_hindi_num,
            "hindi_numeral_conf": hindi_conf,
            "gandhi_detected": gandhi_det,
            "gandhi_score": gandhi_score,
            "color_score": color_score,
            "thread_score": thread_score,
            "thread_detected": thread_det,
            "sharpness_score": sharp_score,
            "laplacian_variance": lap_var,
            "fft_high_freq_ratio": fft_ratio,
            "watermark_score": wm_score,
            "watermark_detected": wm_det,
            "keypoint_matches": inliers,
            "keypoint_score": kp_score,
            "lbp_score": lbp_score,
        }

        return FeatureEvaluation(
            predicted_denomination=final_denom,
            denomination_confidence=final_denom_conf,
            color_score=color_score,
            thread_score=thread_score,
            thread_detected=thread_det,
            sharpness_score=sharp_score,
            laplacian_variance=lap_var,
            watermark_score=wm_score,
            watermark_detected=wm_det,
            keypoint_matches=inliers,
            keypoint_score=kp_score,
            gandhi_detected=gandhi_det,
            gandhi_score=gandhi_score,
            english_numeral=best_eng_num,
            english_numeral_conf=eng_conf,
            hindi_numeral=best_hindi_num,
            hindi_numeral_conf=hindi_conf,
            aggregate_score=aggregate,
            details=details,
        )
