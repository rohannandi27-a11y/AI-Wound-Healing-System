"""
Wound Measurement Module for WoundAI.

Uses NumPy and OpenCV contour geometry to compute pixel-based and
optional physically calibrated (cm / cm²) wound dimensions.
"""

from typing import Dict, Optional

import cv2
import numpy as np


def measure_wound(
    mask: np.ndarray,
    contour: Optional[np.ndarray] = None,
    reference_cm: Optional[float] = None,
    reference_px: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """
    Calculate wound area, perimeter, max width, and max height from a binary mask.

    If both `reference_cm` and `reference_px` are positive, also computes
    physical measurements in cm and cm².
    """
    if mask is None or np.count_nonzero(mask) == 0:
        return {
            "area_px": 0.0,
            "perimeter_px": 0.0,
            "width_px": 0.0,
            "height_px": 0.0,
            "calibrated": False,
            "px_per_cm": None,
            "area_cm2": None,
            "perimeter_cm": None,
            "width_cm": None,
            "height_cm": None,
        }

    # Area in pixels² by counting non-zero mask pixels
    area_px = float(np.count_nonzero(mask))

    if contour is None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {
                "area_px": 0.0,
                "perimeter_px": 0.0,
                "width_px": 0.0,
                "height_px": 0.0,
                "calibrated": False,
                "px_per_cm": None,
                "area_cm2": None,
                "perimeter_cm": None,
                "width_cm": None,
                "height_cm": None,
            }
        contour = max(contours, key=cv2.contourArea)

    perimeter_px = float(cv2.arcLength(contour, closed=True))
    _, _, w, h = cv2.boundingRect(contour)
    width_px = float(w)
    height_px = float(h)

    calibrated = (
        reference_cm is not None
        and reference_px is not None
        and reference_cm > 0
        and reference_px > 0
    )

    if calibrated:
        px_per_cm = float(reference_px) / float(reference_cm)
        area_cm2 = area_px / (px_per_cm ** 2)
        perimeter_cm = perimeter_px / px_per_cm
        width_cm = width_px / px_per_cm
        height_cm = height_px / px_per_cm
    else:
        px_per_cm = None
        area_cm2 = None
        perimeter_cm = None
        width_cm = None
        height_cm = None

    return {
        "area_px": round(area_px, 2),
        "perimeter_px": round(perimeter_px, 2),
        "width_px": round(width_px, 2),
        "height_px": round(height_px, 2),
        "calibrated": calibrated,
        "px_per_cm": round(px_per_cm, 3) if px_per_cm is not None else None,
        "area_cm2": round(area_cm2, 3) if area_cm2 is not None else None,
        "perimeter_cm": round(perimeter_cm, 3) if perimeter_cm is not None else None,
        "width_cm": round(width_cm, 3) if width_cm is not None else None,
        "height_cm": round(height_cm, 3) if height_cm is not None else None,
    }


def calculate_percentage_reduction(initial_area: float, current_area: float) -> Optional[float]:
    """
    Calculate percentage area reduction using:
        ((Initial Area - Current Area) / Initial Area) * 100

    Positive values indicate wound shrinkage (healing).
    Negative values indicate wound expansion.
    """
    if initial_area is None or initial_area <= 0:
        return None
    return round(((initial_area - current_area) / initial_area) * 100.0, 2)
