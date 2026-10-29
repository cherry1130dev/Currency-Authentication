"""
Preprocessing module for currency note detection and rectification.
Handles:
  - Specular glare reduction and illumination balancing (CLAHE in LAB color space)
  - Edge detection and rectangular contour discovery
  - 4-point perspective transform to canonical dimensions
  - Robust fallback to guided central target region when contour is occluded
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from config import AppConfig, DEFAULT_CONFIG


@dataclass
class DetectionResult:
    """Encapsulates the preprocessed currency detection output."""
    warped_image: np.ndarray          # Canonical rectified note (width x height)
    is_detected: bool                 # True if contour was found, False if fallback
    contour_points: Optional[np.ndarray]  # 4 corner points on the input frame
    debug_mask: np.ndarray            # Binary edge / threshold mask for debugging
    bounding_box: Tuple[int, int, int, int]  # (x, y, w, h)


def reduce_glare_and_normalize(image: np.ndarray) -> np.ndarray:
    """
    Normalizes lighting across the image and reduces harsh specular glare
    using CLAHE on the L-channel of the LAB color space.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply Contrast Limited Adaptive Histogram Equalization to L-channel
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    # Highlight dampening for specular reflection
    glare_mask = cv2.threshold(l, 245, 255, cv2.THRESH_BINARY)[1]
    if np.count_nonzero(glare_mask) > 0:
        # Inpaint or smooth glare spots slightly
        cl = cv2.inpaint(cl, glare_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Orders 4 coordinates clockwise:
    [top-left, top-right, bottom-right, bottom-left].
    """
    pts = pts.reshape(4, 2).astype("float32")
    rect = np.zeros((4, 2), dtype="float32")

    # top-left point has smallest sum, bottom-right has largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # top-right has smallest difference (y - x or x - y)
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def perspective_warp(image: np.ndarray, pts: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    Warps a 4-point quadrilateral to a flat rectangular canonical canvas.
    """
    rect = order_points(pts)
    dst = np.array([
        [0, 0],
        [target_w - 1, 0],
        [target_w - 1, target_h - 1],
        [0, target_h - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (target_w, target_h), flags=cv2.INTER_LINEAR)
    return warped


class NotePreprocessor:
    """
    Detects currency note boundaries in camera frames and extracts
    rectified canonical views for feature analysis and ML inference.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.target_w = self.config.canonical_width
        self.target_h = self.config.canonical_height
        self.min_area = self.config.min_contour_area
        self.ar_min = self.config.aspect_ratio_min
        self.ar_max = self.config.aspect_ratio_max

    def detect_and_warp(self, frame: np.ndarray) -> DetectionResult:
        """
        Main pipeline step:
        1. Pre-filter & Glare dampening
        2. Edge detection & morphological closing
        3. Contour filtering & quadrilateral selection
        4. Perspective transform
        5. Return canonical note image and metadata
        """
        h_frame, w_frame = frame.shape[:2]
        clean_frame = reduce_glare_and_normalize(frame)

        gray = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Multi-scale edge detection
        edges = cv2.Canny(blurred, self.config.canny_thresh1, self.config.canny_thresh2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        found_pts = None
        best_contour = None

        for cnt in contours[:6]:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)

            # Check if contour is quadrilateral or close polygon
            if len(approx) == 4 and cv2.isContourConvex(approx):
                # Check aspect ratio
                rect = cv2.minAreaRect(cnt)
                w_box, h_box = rect[1]
                if h_box > 0 and w_box > 0:
                    ar = max(w_box, h_box) / min(w_box, h_box)
                    if self.ar_min <= ar <= self.ar_max:
                        found_pts = approx.reshape(4, 2)
                        best_contour = cnt
                        break

            # Fallback for slightly curved edges: use minAreaRect box points
            if found_pts is None and area > self.min_area * 1.3:
                rect = cv2.minAreaRect(cnt)
                w_box, h_box = rect[1]
                if h_box > 0 and w_box > 0:
                    ar = max(w_box, h_box) / min(w_box, h_box)
                    if self.ar_min <= ar <= self.ar_max:
                        box = cv2.boxPoints(rect)
                        found_pts = np.int32(box)
                        best_contour = cnt
                        break

        if found_pts is not None:
            # Warp to canonical size
            warped = perspective_warp(clean_frame, found_pts, self.target_w, self.target_h)

            # Check orientation: if vertical, rotate 90 degrees
            if warped.shape[0] > warped.shape[1]:
                warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

            x, y, w, h = cv2.boundingRect(best_contour)
            return DetectionResult(
                warped_image=warped,
                is_detected=True,
                contour_points=found_pts,
                debug_mask=closed_edges,
                bounding_box=(x, y, w, h)
            )

        # Fallback: guided center crop when no clear border is segmented
        guide_w = int(w_frame * 0.72)
        guide_h = int(guide_w / 2.14)  # standard Indian rupee aspect ratio
        gx = max(0, (w_frame - guide_w) // 2)
        gy = max(0, (h_frame - guide_h) // 2)

        crop = clean_frame[gy:gy + guide_h, gx:gx + guide_w]
        warped = cv2.resize(crop, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)

        fallback_pts = np.array([
            [gx, gy],
            [gx + guide_w, gy],
            [gx + guide_w, gy + guide_h],
            [gx, gy + guide_h]
        ], dtype=np.int32)

        return DetectionResult(
            warped_image=warped,
            is_detected=False,
            contour_points=fallback_pts,
            debug_mask=closed_edges,
            bounding_box=(gx, gy, guide_w, guide_h)
        )
