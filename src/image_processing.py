"""
Image Processing Module for WoundAI.

IMPORTANT:
All functions in this module use classical computer vision / image processing
(OpenCV color-space thresholding, morphological filtering, and contour detection).
They do NOT use a trained deep learning / AI segmentation model.
"""

from io import BytesIO
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Load and validate an uploaded image (JPG, JPEG, PNG) as an RGB NumPy array."""
    if not image_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        pil_img = Image.open(BytesIO(image_bytes))
        pil_img.verify()  # Verify file integrity
        pil_img = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG photograph."
        ) from exc

    rgb_array = np.array(pil_img, dtype=np.uint8)
    if rgb_array.ndim != 3 or rgb_array.shape[0] < 20 or rgb_array.shape[1] < 20:
        raise ValueError("Image is too small to analyse (minimum 20x20 pixels).")

    return rgb_array


def _count_touched_edges(contour: np.ndarray, width: int, height: int, margin: int = 3) -> int:
    """Count how many image borders a contour touches."""
    x, y, w, h = cv2.boundingRect(contour)
    touched = 0
    if x <= margin:
        touched += 1
    if y <= margin:
        touched += 1
    if (x + w) >= (width - margin):
        touched += 1
    if (y + h) >= (height - margin):
        touched += 1
    return touched


def segment_wound_auto(
    rgb_image: np.ndarray,
    sensitivity: int = 50,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, object]:
    """
    Attempt automatic wound boundary detection using OpenCV image processing.

    Steps:
    1. Convert RGB image to LAB and HSV color spaces.
    2. Use the LAB 'a' channel (red-green axis) and HSV saturation to highlight
       reddish/pink/inflamed or darker wound tissue relative to surrounding skin.
    3. Apply Gaussian blur and morphological open/close to clean noise.
    4. Extract contours and select the most plausible wound region.
    5. Check reliability; if uncertain, return a warning so the user can
       manually correct the boundary instead of forcing a bad measurement.

    Args:
        rgb_image: Input RGB image (H, W, 3).
        sensitivity: Slider value 10..90 controlling threshold strictness.
                     Higher sensitivity detects fainter redness/larger regions.
        roi_box: Optional (x1, y1, x2, y2) region of interest in pixels.

    Returns:
        Dictionary with keys: 'mask', 'contour', 'confident', 'warning', 'method'.
    """
    height, width = rgb_image.shape[:2]
    total_pixels = float(height * width)

    # Smooth slightly to reduce skin texture noise
    blurred = cv2.GaussianBlur(rgb_image, (5, 5), 0)

    # Convert to LAB: 'a' channel is higher for red/pink tones
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)
    _, a_channel, _ = cv2.split(lab)

    # Convert to HSV: wound tissue often has distinct saturation and red/pink hue
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
    h_channel, s_channel, v_channel = cv2.split(hsv)

    # Compute adaptive threshold offset from sensitivity (10..90)
    # Higher sensitivity -> lower threshold -> includes more pixels
    sens_clamped = max(10, min(90, int(sensitivity)))
    mean_a = float(np.mean(a_channel))
    std_a = float(np.std(a_channel))

    # Redness threshold in LAB 'a' channel
    a_thresh = mean_a + (1.0 - (sens_clamped - 10) / 80.0) * max(std_a * 1.1, 10.0)
    red_mask = (a_channel > a_thresh) & (s_channel > 35) & (v_channel > 30)

    # Also capture darker/red-hue regions (e.g., scabs or deep wounds)
    hue_red = (h_channel <= 15) | (h_channel >= 165)
    dark_wound = hue_red & (s_channel > 55) & (v_channel < 160) & (a_channel > mean_a + 4)

    combined = np.where(red_mask | dark_wound, 255, 0).astype(np.uint8)

    # Restrict to ROI if provided
    if roi_box is not None:
        x1, y1, x2, y2 = roi_box
        roi_mask = np.zeros_like(combined)
        roi_mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = 255
        combined = cv2.bitwise_and(combined, roi_mask)

    # Morphological cleanup: close small holes, open to remove tiny specks
    kernel_size = max(5, (min(height, width) // 80) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter out tiny noise (<0.15% of image) and huge background (>80% of image)
    min_area = total_pixels * 0.0015
    max_area = total_pixels * 0.80
    valid_contours = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]

    if not valid_contours:
        empty_mask = np.zeros((height, width), dtype=np.uint8)
        return {
            "mask": empty_mask,
            "contour": None,
            "confident": False,
            "warning": (
                "Automatic segmentation could not reliably detect a wound region. "
                "Try adjusting the sensitivity slider, setting a Region of Interest, "
                "or switching to Manual Boundary Correction."
            ),
            "method": "OpenCV Automatic Color & Contour Segmentation",
        }

    # Pick the largest valid contour
    best_contour = max(valid_contours, key=cv2.contourArea)
    best_area = cv2.contourArea(best_contour)

    # Build clean mask from the selected contour
    final_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(final_mask, [best_contour], -1, 255, thickness=cv2.FILLED)

    # Check uncertainty heuristics
    warnings = []
    area_ratio = best_area / total_pixels
    if area_ratio < 0.002:
        warnings.append("Detected region is very small (<0.2% of image).")
    elif area_ratio > 0.70:
        warnings.append("Detected region covers most of the image (>70%).")

    if _count_touched_edges(best_contour, width, height) >= 3:
        warnings.append("Detected region touches multiple image edges (possible lighting/background artifact).")

    if std_a < 4.5:
        warnings.append("Low color contrast between wound and surrounding skin.")

    warning_msg = None
    confident = True
    if warnings:
        confident = False
        warning_msg = (
            "Automatic segmentation is uncertain: "
            + " ".join(warnings)
            + " Please verify or use Manual Boundary Correction before saving."
        )

    return {
        "mask": final_mask,
        "contour": best_contour,
        "confident": confident,
        "warning": warning_msg,
        "method": "OpenCV Automatic Color & Contour Segmentation",
    }


def segment_wound_manual_ellipse(
    rgb_image: np.ndarray,
    center_x_pct: float,
    center_y_pct: float,
    width_pct: float,
    height_pct: float,
    angle_deg: float = 0.0,
) -> Dict[str, object]:
    """
    Create a manual elliptical wound mask from percentage-based user controls.
    Useful when automatic color segmentation is inaccurate due to lighting or skin tone.
    """
    height, width = rgb_image.shape[:2]
    cx = int(np.clip(center_x_pct / 100.0, 0.0, 1.0) * width)
    cy = int(np.clip(center_y_pct / 100.0, 0.0, 1.0) * height)
    rx = max(2, int((np.clip(width_pct / 100.0, 0.01, 1.0) * width) / 2.0))
    ry = max(2, int((np.clip(height_pct / 100.0, 0.01, 1.0) * height) / 2.0))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), float(angle_deg), 0, 360, 255, thickness=-1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = contours[0] if contours else None

    return {
        "mask": mask,
        "contour": contour,
        "confident": True,
        "warning": None,
        "method": "Manual Elliptical Boundary Correction",
    }


def create_overlay_image(
    rgb_image: np.ndarray,
    mask: np.ndarray,
    contour: Optional[np.ndarray] = None,
    overlay_color: Tuple[int, int, int] = (20, 184, 166),
    alpha: float = 0.35,
) -> np.ndarray:
    """
    Overlay the segmented wound mask and boundary contour onto the original image.

    Default overlay_color is soft teal (20, 184, 166).
    """
    output = rgb_image.copy()
    if mask is None or np.count_nonzero(mask) == 0:
        return output

    colored = np.zeros_like(output, dtype=np.uint8)
    colored[:, :] = overlay_color

    mask_bool = mask > 0
    blended = cv2.addWeighted(output, 1.0 - alpha, colored, alpha, 0)
    output[mask_bool] = blended[mask_bool]

    # Draw crisp boundary outline
    if contour is not None:
        cv2.drawContours(output, [contour], -1, overlay_color, thickness=3)
    else:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(output, contours, -1, overlay_color, thickness=3)

    return output


def draw_calibration_line(
    rgb_image: np.ndarray,
    x1_pct: float,
    y1_pct: float,
    x2_pct: float,
    y2_pct: float,
) -> Tuple[np.ndarray, float]:
    """
    Draw a reference measurement line on a copy of the image and return
    (annotated_image, pixel_length).
    """
    height, width = rgb_image.shape[:2]
    x1 = int(np.clip(x1_pct / 100.0, 0.0, 1.0) * width)
    y1 = int(np.clip(y1_pct / 100.0, 0.0, 1.0) * height)
    x2 = int(np.clip(x2_pct / 100.0, 0.0, 1.0) * width)
    y2 = int(np.clip(y2_pct / 100.0, 0.0, 1.0) * height)

    annotated = rgb_image.copy()
    # Navy/teal high-contrast reference line with end markers
    cv2.line(annotated, (x1, y1), (x2, y2), (15, 23, 42), thickness=4)
    cv2.line(annotated, (x1, y1), (x2, y2), (56, 189, 248), thickness=2)
    cv2.circle(annotated, (x1, y1), 6, (13, 148, 136), -1)
    cv2.circle(annotated, (x2, y2), 6, (13, 148, 136), -1)

    pixel_length = float(np.hypot(x2 - x1, y2 - y1))
    return annotated, pixel_length
