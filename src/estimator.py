"""
Simple Experimental Healing Time Estimator for WoundAI.

IMPORTANT:
This module uses simple linear mathematics (ordinary least-squares line fitting
via NumPy) to estimate an experimental trend. It is NOT a clinical prediction
model and must NEVER be used to guarantee a medical healing date.
"""

from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np


def _parse_date(date_str: str) -> date:
    return datetime.strptime(date_str[:10], "%Y-%m-%d").date()


def estimate_healing_timeline(
    dates: List[str],
    areas: List[float],
    target_area: float = 0.0,
    redness_scores: Optional[List[Optional[float]]] = None,
) -> Dict[str, Any]:
    """
    Estimate area trend, redness change, and experimental healing timeframe:

    - CASE A (1 observation): Insufficient data for estimation.
    - CASE B (2 observations): Computes area/redness change; if area decreased,
      provides a LOW-CONFIDENCE experimental linear projection.
    - CASE C (3+ observations): Computes linear regression trend and considers
      both area and redness history.

    If area is unchanged or increasing, no healing date is invented.
    """
    n_obs = len(dates)
    if n_obs != len(areas) or n_obs == 0:
        return {
            "case": "INSUFFICIENT",
            "reliable": False,
            "confidence_label": "Insufficient Data",
            "avg_daily_change": None,
            "slope_per_day": None,
            "redness_change": None,
            "days_remaining": None,
            "estimated_target_date": None,
            "message": "Insufficient data for estimation.",
            "trend_dates": [],
            "trend_areas": [],
        }

    # Compute redness change if available
    redness_change = None
    if redness_scores and len(redness_scores) == n_obs:
        valid_red = [r for r in redness_scores if r is not None]
        if len(valid_red) >= 2:
            redness_change = round(float(valid_red[-1]) - float(valid_red[0]), 1)

    # CASE A: Only ONE observation available
    if n_obs == 1:
        return {
            "case": "CASE_A_SINGLE",
            "reliable": False,
            "confidence_label": "Insufficient Data",
            "avg_daily_change": None,
            "slope_per_day": None,
            "redness_change": None,
            "days_remaining": None,
            "estimated_target_date": None,
            "message": (
                "Insufficient data for estimation: only 1 observation is available. "
                "Another observation on a later date is needed to calculate a trend."
            ),
            "trend_dates": [],
            "trend_areas": [],
        }

    parsed_dates = [_parse_date(d) for d in dates]
    start_date = parsed_dates[0]
    days = np.array([(d - start_date).days for d in parsed_dates], dtype=float)
    y = np.array(areas, dtype=float)

    total_span_days = float(days[-1] - days[0])
    if total_span_days <= 0:
        return {
            "case": "CASE_B_TWO" if n_obs == 2 else "CASE_C_MULTI",
            "reliable": False,
            "confidence_label": "Insufficient Data",
            "avg_daily_change": None,
            "slope_per_day": None,
            "redness_change": redness_change,
            "days_remaining": None,
            "estimated_target_date": None,
            "message": "Insufficient data for estimation: observations must span at least 1 day.",
            "trend_dates": [],
            "trend_areas": [],
        }

    # Simple linear fit: area = slope * day + intercept
    slope, intercept = np.polyfit(days, y, 1)
    avg_daily_change = float((y[-1] - y[0]) / total_span_days)

    trend_x = list(days)
    trend_y = [max(0.0, float(slope * d + intercept)) for d in trend_x]
    trend_dates = [(start_date + timedelta(days=int(d))).isoformat() for d in trend_x]

    case_id = "CASE_B_TWO" if n_obs == 2 else "CASE_C_MULTI"

    # Unchanged or increasing wound area -> do NOT invent a healing date
    if slope >= -1e-6:
        trend_desc = "unchanged" if abs(avg_daily_change) < 1e-4 else "increasing"
        return {
            "case": case_id,
            "reliable": False,
            "confidence_label": "Non-Decreasing Trend",
            "avg_daily_change": round(avg_daily_change, 3),
            "slope_per_day": round(float(slope), 3),
            "redness_change": redness_change,
            "days_remaining": None,
            "estimated_target_date": None,
            "message": (
                f"Measured wound area is {trend_desc} (not decreasing). "
                "No experimental healing date is projected."
            ),
            "trend_dates": trend_dates,
            "trend_areas": [round(v, 3) for v in trend_y],
        }

    latest_area = float(y[-1])
    latest_day = float(days[-1])

    if latest_area <= target_area:
        return {
            "case": case_id,
            "reliable": True,
            "confidence_label": (
                "LOW-CONFIDENCE Experimental Estimate" if n_obs == 2 else "Experimental Linear Trend"
            ),
            "avg_daily_change": round(avg_daily_change, 3),
            "slope_per_day": round(float(slope), 3),
            "redness_change": redness_change,
            "days_remaining": 0,
            "estimated_target_date": parsed_dates[-1].isoformat(),
            "message": "Latest measured area has already reached or passed the target area.",
            "trend_dates": trend_dates,
            "trend_areas": [round(v, 3) for v in trend_y],
        }

    t_target = (target_area - intercept) / slope
    days_remaining = int(np.ceil(t_target - latest_day))
    if days_remaining <= 0:
        days_remaining = 1

    if days_remaining > 365:
        return {
            "case": case_id,
            "reliable": False,
            "confidence_label": "Insufficient / Slow Trend",
            "avg_daily_change": round(avg_daily_change, 3),
            "slope_per_day": round(float(slope), 3),
            "redness_change": redness_change,
            "days_remaining": None,
            "estimated_target_date": None,
            "message": (
                "Insufficient data for estimation: projected timeline exceeds 365 days "
                "due to a very slow rate of change."
            ),
            "trend_dates": trend_dates,
            "trend_areas": [round(v, 3) for v in trend_y],
        }

    est_date = parsed_dates[-1] + timedelta(days=days_remaining)
    proj_dates = trend_dates + [est_date.isoformat()]
    proj_areas = trend_y + [max(0.0, float(target_area))]

    red_note = ""
    if redness_change is not None:
        if redness_change > 5.0:
            red_note = f" Redness increased (+{redness_change:.1f} pts); continue monitoring closely."
        elif redness_change < -5.0:
            red_note = f" Redness decreased ({redness_change:.1f} pts)."
        else:
            red_note = f" Redness remained relatively stable ({redness_change:+.1f} pts)."

    if n_obs == 2:
        conf_label = "LOW-CONFIDENCE Experimental Estimate"
        msg = (
            f"LOW-CONFIDENCE experimental projection (based on only 2 observations, which provide "
            f"very limited information): ~{days_remaining} days from latest observation "
            f"(around {est_date.isoformat()}).{red_note}"
        )
    else:
        conf_label = "Experimental Linear Trend"
        msg = (
            f"Experimental linear projection (3+ observations, not a guaranteed medical date): "
            f"~{days_remaining} days from latest observation (around {est_date.isoformat()}).{red_note}"
        )

    return {
        "case": case_id,
        "reliable": True,
        "confidence_label": conf_label,
        "avg_daily_change": round(avg_daily_change, 3),
        "slope_per_day": round(float(slope), 3),
        "redness_change": redness_change,
        "days_remaining": days_remaining,
        "estimated_target_date": est_date.isoformat(),
        "message": msg,
        "trend_dates": proj_dates,
        "trend_areas": [round(v, 3) for v in proj_areas],
    }
