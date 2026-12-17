"""
Wound Measurement Module for WoundAI.

Uses NumPy and OpenCV contour geometry to compute pixel-based and
optional physically calibrated (cm / cm²) wound dimensions from the
segmented wound mask only.
"""

from typing import Any, Dict, Optional

import cv2
import numpy as np


def measure_wound(
    mask: np.ndarray,
    contour: Optional[np.ndarray] = None,
    reference_cm: Optional[float] = None,
    reference_px: Optional[float] = None,
    confident: bool = True,
    uncertainty_note: Optional[str] = None,
    redness_score: Optional[float] = None,
    quality_warning: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Calculate wound area, perimeter, max width, and max height from a binary mask.

    Only non-zero pixels inside `mask` are measured.
    Physical measurements (cm / cm²) are computed ONLY when valid positive
    calibration (`reference_cm > 0` and `reference_px > 0`) is provided.
    Uncertain segmentations are clearly labelled via `uncertain` and `uncertainty_note`.
    """
    is_uncertain = not bool(confident)
    note = uncertainty_note if is_uncertain else None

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
            "uncertain": True,
            "uncertainty_note": note or "No wound mask pixels detected.",
            "redness_score": redness_score,
            "quality_warning": quality_warning,
        }

    # Ensure strictly binary mask so only the segmented wound region is counted
    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    area_px = float(np.count_nonzero(binary_mask))

    if contour is None:
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
                "uncertain": True,
                "uncertainty_note": note or "No valid wound contour found.",
                "redness_score": redness_score,
                "quality_warning": quality_warning,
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
        "uncertain": is_uncertain,
        "uncertainty_note": note,
        "redness_score": redness_score,
        "quality_warning": quality_warning,
    }


def compute_monitoring_status(
    area_pct_reduction: Optional[float] = None,
    redness_score: Optional[float] = None,
    redness_change: Optional[float] = None,
    uncertain: bool = False,
) -> Dict[str, str]:
    """
    Combine wound area trend and redness score into a non-diagnostic
    educational monitoring status.

    IMPORTANT: This is NOT a medically validated severity score and does NOT
    diagnose infection or claim that healing will take longer.
    """
    if uncertain:
        return {
            "status": "Uncertain / Needs Review",
            "reason": "Segmentation confidence is low; please verify the wound boundary.",
        }

    if area_pct_reduction is not None and area_pct_reduction < -5.0:
        return {
            "status": "Requires Attention",
            "reason": "Measured wound area increased compared to the baseline observation.",
        }

    if redness_change is not None and redness_change >= 15.0:
        return {
            "status": "Requires Attention",
            "reason": (
                "Redness score increased noticeably since the previous observation "
                "(not a diagnosis of infection)."
            ),
        }

    if redness_score is not None and redness_score >= 65.0:
        return {
            "status": "Requires Attention",
            "reason": (
                "Elevated redness score observed (requires visual review; redness alone "
                "does not prove infection or predict longer healing)."
            ),
        }

    if area_pct_reduction is not None and area_pct_reduction >= 5.0:
        return {
            "status": "Improving Trend",
            "reason": "Measured wound area has decreased with stable or low-to-moderate redness.",
        }

    if area_pct_reduction is None:
        return {
            "status": "Baseline Recorded",
            "reason": "Single observation recorded; add a follow-up observation to track trends.",
        }

    return {
        "status": "Stable / Monitoring",
        "reason": "Measured wound area and redness are relatively unchanged.",
    }


def calculate_percentage_reduction(initial_area: float, current_area: float) -> Optional[float]:
    """
    Calculate percentage area reduction using:
        ((Initial Area - Current Area) / Initial Area) * 100

    Positive values indicate geometric area shrinkage.
    Negative values indicate geometric area expansion.
    Note: Surface area reduction is a geometric metric, not a clinical healing percentage.
    """
    if initial_area is None or initial_area <= 0:
        return None
    return round(((initial_area - current_area) / initial_area) * 100.0, 2)
