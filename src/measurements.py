"""
Wound Measurement Module for WoundAI.

Uses NumPy and OpenCV contour geometry to compute pixel-based and
optional physically calibrated (cm / cm²) wound dimensions from the
segmented wound mask only.
"""

from typing import Any, Dict, List, Optional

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


def _pct_change(prev_val: Optional[float], curr_val: Optional[float]) -> Optional[float]:
    """Return signed percentage change: ((curr - prev) / prev) * 100."""
    if prev_val is None or curr_val is None or prev_val <= 0:
        return None
    return round(((curr_val - prev_val) / prev_val) * 100.0, 1)


def analyze_observation_history(observations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyse a chronological list of observations for one wound, considering
    latest vs previous observation, overall trend, image quality, calibration
    consistency, and segmentation confidence.

    Returns one of 5 monitoring statuses:
      - IMPROVING TREND
      - NO CLEAR CHANGE
      - MIXED TREND
      - NEEDS ATTENTION
      - INSUFFICIENT DATA
    """
    n_obs = len(observations)
    if n_obs == 0:
        return {
            "status": "INSUFFICIENT DATA",
            "confidence": "Low",
            "unit": "px²",
            "prev_area": None,
            "curr_area": None,
            "area_change_pct": None,
            "overall_area_change_pct": None,
            "prev_redness": None,
            "curr_redness": None,
            "redness_change_pct": None,
            "redness_change_pts": None,
            "reason": "No observations recorded yet.",
            "summary": "Insufficient data: no observations are available for this wound yet.",
        }

    all_cal = all(bool(o.get("calibrated")) and o.get("area_cm2") is not None for o in observations)
    none_cal = all(not bool(o.get("calibrated")) for o in observations)
    inconsistent_cal = not (all_cal or none_cal)

    unit = "cm²" if all_cal else "px²"
    areas = [float(o["area_cm2"]) if all_cal else float(o["area_px"]) for o in observations]
    curr_area = areas[-1]
    curr_redness = (
        float(observations[-1]["redness_score"])
        if observations[-1].get("redness_score") is not None
        else None
    )

    if n_obs < 2:
        return {
            "status": "INSUFFICIENT DATA",
            "confidence": "Low",
            "unit": unit,
            "prev_area": None,
            "curr_area": round(curr_area, 2),
            "area_change_pct": None,
            "overall_area_change_pct": None,
            "prev_redness": None,
            "curr_redness": round(curr_redness, 1) if curr_redness is not None else None,
            "redness_change_pct": None,
            "redness_change_pts": None,
            "reason": "Only one observation is available; at least two observations are needed to assess a trend.",
            "summary": (
                f"Only one observation is recorded (measured area: {curr_area:.1f} {unit}"
                + (f", redness score: {curr_redness:.1f}/100" if curr_redness is not None else "")
                + "). At least two observations are needed before a monitoring trend can be determined."
            ),
        }

    prev_obs = observations[-2]
    curr_obs = observations[-1]
    prev_area = areas[-2]
    init_area = areas[0]

    area_change_pct = _pct_change(prev_area, curr_area)
    overall_area_change_pct = _pct_change(init_area, curr_area)

    prev_redness = (
        float(prev_obs["redness_score"]) if prev_obs.get("redness_score") is not None else None
    )
    redness_change_pct = _pct_change(prev_redness, curr_redness)
    redness_change_pts = (
        round(curr_redness - prev_redness, 1)
        if prev_redness is not None and curr_redness is not None
        else None
    )

    # Check data reliability: calibration consistency, uncertain segmentation, or poor quality
    has_uncertain = bool(curr_obs.get("uncertain")) or bool(prev_obs.get("uncertain"))
    has_poor_quality = bool(curr_obs.get("quality_warning")) or bool(prev_obs.get("quality_warning"))

    if inconsistent_cal or has_uncertain or has_poor_quality:
        reasons = []
        if inconsistent_cal:
            reasons.append("calibration is inconsistent across observations (mixed calibrated and uncalibrated images)")
        if has_uncertain:
            reasons.append("segmentation confidence is low on one or both recent observations")
        if has_poor_quality:
            reasons.append("poor lighting or image quality was detected")
        reason_text = "; ".join(reasons).capitalize() + "."
        return {
            "status": "INSUFFICIENT DATA",
            "confidence": "Low",
            "unit": unit,
            "prev_area": round(prev_area, 2),
            "curr_area": round(curr_area, 2),
            "area_change_pct": area_change_pct,
            "overall_area_change_pct": overall_area_change_pct,
            "prev_redness": round(prev_redness, 1) if prev_redness is not None else None,
            "curr_redness": round(curr_redness, 1) if curr_redness is not None else None,
            "redness_change_pct": redness_change_pct,
            "redness_change_pts": redness_change_pts,
            "reason": reason_text,
            "summary": (
                f"Data reliability is limited because {'; '.join(reasons)}. "
                "Confident monitoring conclusions cannot be drawn until consistent, clear observations are recorded."
            ),
        }

    # Build human-readable change phrases from actual stored measurements
    if area_change_pct is not None:
        if area_change_pct > 0:
            area_phrase = f"measured area has increased by {abs(area_change_pct):.1f}%"
        elif area_change_pct < 0:
            area_phrase = f"measured area has decreased by {abs(area_change_pct):.1f}%"
        else:
            area_phrase = "measured area has remained unchanged (0.0%)"
    else:
        area_phrase = "measured area change could not be computed"

    if redness_change_pct is not None:
        if redness_change_pct > 0:
            red_phrase = f"the redness score has increased by {abs(redness_change_pct):.1f}%"
        elif redness_change_pct < 0:
            red_phrase = f"the redness score has decreased by {abs(redness_change_pct):.1f}%"
        else:
            red_phrase = "the redness score has remained unchanged (0.0%)"
    elif redness_change_pts is not None:
        if redness_change_pts > 0:
            red_phrase = f"the redness score has increased by {abs(redness_change_pts):.1f} points"
        elif redness_change_pts < 0:
            red_phrase = f"the redness score has decreased by {abs(redness_change_pts):.1f} points"
        else:
            red_phrase = "the redness score has remained unchanged"
    else:
        red_phrase = "redness change was not recorded"

    # Classify trend using area and redness together
    area_inc = area_change_pct is not None and area_change_pct >= 5.0
    area_dec = area_change_pct is not None and area_change_pct <= -5.0
    overall_area_inc = overall_area_change_pct is not None and overall_area_change_pct >= 5.0

    red_inc_substantial = (
        (redness_change_pts is not None and redness_change_pts >= 10.0)
        or (redness_change_pct is not None and redness_change_pct >= 15.0)
    )
    red_inc = (
        (redness_change_pts is not None and redness_change_pts >= 5.0)
        or (redness_change_pct is not None and redness_change_pct >= 8.0)
    )
    red_dec = (
        (redness_change_pts is not None and redness_change_pts <= -5.0)
        or (redness_change_pct is not None and redness_change_pct <= -8.0)
    )

    confidence = "Moderate-High" if n_obs >= 3 else "Low-Moderate (2 observations)"

    if (area_inc and not red_dec) or (overall_area_inc and not red_dec) or (red_inc_substantial and not area_dec):
        status = "NEEDS ATTENTION"
        reason = "Measured wound area is increasing or redness increased substantially across observations."
        summary = (
            f"Compared with the previous observation, {area_phrase}, while {red_phrase}. "
            "These measurements suggest a worsening trend that needs attention. "
            "Assessment by a qualified healthcare professional is recommended."
        )
    elif (area_inc and red_dec) or (area_dec and red_inc):
        status = "MIXED TREND"
        reason = "One measurement improved while the other worsened between observations."
        summary = (
            f"Compared with the previous observation, {area_phrase}, while {red_phrase}. "
            "These measurements show a mixed trend. A reduction in redness does not necessarily "
            "mean the wound is healing. Consider having the wound assessed by a healthcare professional."
        )
    elif area_dec and not red_inc:
        status = "IMPROVING TREND"
        reason = "Measured wound area decreased and redness decreased or remained stable."
        summary = (
            f"Compared with the previous observation, {area_phrase}, while {red_phrase}. "
            "This is an encouraging measurement trend, though it is not proof of medical healing."
        )
    else:
        status = "NO CLEAR CHANGE"
        reason = "Both wound area and redness remained relatively stable."
        summary = (
            f"Compared with the previous observation, {area_phrase}, and {red_phrase}. "
            "There is no significant measurable change between these observations."
        )

    return {
        "status": status,
        "confidence": confidence,
        "unit": unit,
        "prev_area": round(prev_area, 2),
        "curr_area": round(curr_area, 2),
        "area_change_pct": area_change_pct,
        "overall_area_change_pct": overall_area_change_pct,
        "prev_redness": round(prev_redness, 1) if prev_redness is not None else None,
        "curr_redness": round(curr_redness, 1) if curr_redness is not None else None,
        "redness_change_pct": redness_change_pct,
        "redness_change_pts": redness_change_pts,
        "reason": reason,
        "summary": summary,
    }


def generate_care_guidance(monitoring_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate practical, easy-to-understand educational wound-care guidance
    based on the monitoring status.

    IMPORTANT RESTRICTIONS:
    - Does NOT recommend massaging the wound, applying ice/very cold water,
      or any home remedies.
    - Does NOT prescribe medicines, creams, or antibiotics.
    - Does NOT claim any suggestion guarantees healing.
    - Clearly distinguishes general educational information from medical advice.
    """
    status = monitoring_result.get("status", "INSUFFICIENT DATA")
    area_pct = monitoring_result.get("area_change_pct")
    red_pct = monitoring_result.get("redness_change_pct")

    base_care = [
        "Keep the area clean and follow appropriate wound-cleaning instructions.",
        "Avoid rubbing, scratching, or applying pressure to the affected area.",
        "Protect the area from friction and further irritation.",
        "Follow appropriate dressing and wound-care instructions from a healthcare professional.",
        "Monitor changes in size, redness, and other visible characteristics.",
        "Seek professional medical assessment if the wound is enlarging, becoming more painful, developing discharge, or accompanied by fever.",
    ]

    if status == "IMPROVING TREND":
        explanation = (
            "Your recent measurements show an encouraging downward trend in wound area with stable or decreasing redness. "
            "Continue appropriate wound care and regular monitoring, as measurement trends alone do not guarantee full healing."
        )
        specific = [
            "Continue consistent wound-care and dressing routines advised by a healthcare professional.",
            "Take follow-up photographs under similar lighting and distance to keep tracking reliable.",
        ] + base_care
    elif status == "NO CLEAR CHANGE":
        explanation = (
            "Measurements show no significant change in wound area or redness since the previous observation. "
            "Continue monitoring and consider seeking professional advice if progress is not occurring."
        )
        specific = [
            "Continue monitoring with clear, well-lit photographs over the next few days.",
            "Consider consulting a healthcare professional if you do not see expected improvement.",
        ] + base_care
    elif status == "MIXED TREND":
        area_dir = (
            f"area changed by {area_pct:+.1f}%" if area_pct is not None else "area changed"
        )
        red_dir = (
            f"redness changed by {red_pct:+.1f}%" if red_pct is not None else "redness changed"
        )
        explanation = (
            f"Measurements show a mixed trend ({area_dir}, while {red_dir}). "
            "Because one measurement improved while the other worsened, professional assessment is recommended."
        )
        specific = [
            "Have the wound assessed by a qualified healthcare professional to review the mixed changes.",
            "Do not assume the wound is healing based on a drop in redness alone.",
        ] + base_care
    elif status == "NEEDS ATTENTION":
        explanation = (
            "Measurements indicate that the wound area is enlarging, redness has increased substantially, "
            "or multiple indicators are worsening. Prompt professional medical assessment is recommended."
        )
        specific = [
            "Arrange prompt assessment by a qualified healthcare professional.",
            "Do not wait for another automated measurement if the wound looks worse or feels more painful.",
        ] + base_care
    else:  # INSUFFICIENT DATA
        explanation = (
            "More reliable observations are needed before drawing a monitoring conclusion. "
            "Ensure photos have clear lighting, consistent calibration, and accurate wound boundaries."
        )
        specific = [
            "Record at least two clear, well-lit observations using consistent calibration.",
            "Use Manual Boundary Correction if automatic segmentation appears uncertain.",
        ] + base_care

    return {
        "heading": "Recommended Care and Next Steps",
        "status": status,
        "explanation": explanation,
        "next_steps": specific,
        "disclaimer": (
            "Educational Notice: This information is general educational guidance only—not "
            "professional medical advice, diagnosis, or a prescription. Always follow guidance "
            "from a qualified healthcare professional."
        ),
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
