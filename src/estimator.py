"""
Simple Experimental Healing Time Estimator for WoundAI.

IMPORTANT:
This module uses simple linear mathematics (ordinary least-squares line fitting
via NumPy) to estimate an experimental trend. It is NOT a clinical prediction
model and must NEVER be used to guarantee a medical healing date.
"""

from datetime import date, datetime, timedelta
from typing import Any, Dict, List

import numpy as np


def _parse_date(date_str: str) -> date:
    return datetime.strptime(date_str[:10], "%Y-%m-%d").date()


def estimate_healing_timeline(
    dates: List[str],
    areas: List[float],
    target_area: float = 0.0,
) -> Dict[str, Any]:
    """
    Estimate average daily area change and approximate experimental days
    to reach `target_area` using simple linear regression.

    Args:
        dates: Chronologically ordered ISO date strings ('YYYY-MM-DD').
        areas: Corresponding wound area values (all in same unit: cm² or px²).
        target_area: User-defined target area (>= 0).

    Returns:
        Dictionary with trend statistics, reliability flag, message, and
        projected trend line coordinates for plotting.
    """
    if len(dates) != len(areas) or len(dates) < 2:
        return {
            "reliable": False,
            "avg_daily_change": None,
            "slope_per_day": None,
            "days_remaining": None,
            "estimated_target_date": None,
            "message": (
                "At least 2 observations on different dates are required to calculate "
                "average daily change, and 3+ observations for an experimental timeline."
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
            "reliable": False,
            "avg_daily_change": None,
            "slope_per_day": None,
            "days_remaining": None,
            "estimated_target_date": None,
            "message": "Observations must span at least 1 day to estimate a daily healing rate.",
            "trend_dates": [],
            "trend_areas": [],
        }

    # Simple linear fit: area = slope * day + intercept
    slope, intercept = np.polyfit(days, y, 1)
    avg_daily_change = float((y[-1] - y[0]) / total_span_days)

    # Trend line over observed range
    trend_x = list(days)
    trend_y = [max(0.0, float(slope * d + intercept)) for d in trend_x]
    trend_dates = [(start_date + timedelta(days=int(d))).isoformat() for d in trend_x]

    if len(dates) < 3:
        return {
            "reliable": False,
            "avg_daily_change": round(avg_daily_change, 3),
            "slope_per_day": round(float(slope), 3),
            "days_remaining": None,
            "estimated_target_date": None,
            "message": (
                "Insufficient observations for an experimental timeline (minimum 3 observations "
                "recommended). Showing observed average daily change only."
            ),
            "trend_dates": trend_dates,
            "trend_areas": [round(v, 3) for v in trend_y],
        }

    if slope >= -1e-6:
        return {
            "reliable": False,
            "avg_daily_change": round(avg_daily_change, 3),
            "slope_per_day": round(float(slope), 3),
            "days_remaining": None,
            "estimated_target_date": None,
            "message": (
                "Measured wound area is not decreasing consistently (flat or increasing trend). "
                "An experimental healing timeline is not shown."
            ),
            "trend_dates": trend_dates,
            "trend_areas": [round(v, 3) for v in trend_y],
        }

    latest_area = float(y[-1])
    latest_day = float(days[-1])

    if latest_area <= target_area:
        return {
            "reliable": True,
            "avg_daily_change": round(avg_daily_change, 3),
            "slope_per_day": round(float(slope), 3),
            "days_remaining": 0,
            "estimated_target_date": parsed_dates[-1].isoformat(),
            "message": "Latest measured area has already reached or passed the target area.",
            "trend_dates": trend_dates,
            "trend_areas": [round(v, 3) for v in trend_y],
        }

    # Solve: target_area = slope * t_target + intercept
    t_target = (target_area - intercept) / slope
    days_remaining = int(np.ceil(t_target - latest_day))

    if days_remaining <= 0:
        days_remaining = 1
    if days_remaining > 365:
        return {
            "reliable": False,
            "avg_daily_change": round(avg_daily_change, 3),
            "slope_per_day": round(float(slope), 3),
            "days_remaining": None,
            "estimated_target_date": None,
            "message": (
                "Projected timeline exceeds 365 days due to a very slow rate of change. "
                "More observations are needed for a meaningful experimental estimate."
            ),
            "trend_dates": trend_dates,
            "trend_areas": [round(v, 3) for v in trend_y],
        }

    est_date = parsed_dates[-1] + timedelta(days=days_remaining)

    # Extend projected trend line to target date
    proj_dates = trend_dates + [est_date.isoformat()]
    proj_areas = trend_y + [max(0.0, float(target_area))]

    return {
        "reliable": True,
        "avg_daily_change": round(avg_daily_change, 3),
        "slope_per_day": round(float(slope), 3),
        "days_remaining": days_remaining,
        "estimated_target_date": est_date.isoformat(),
        "message": (
            f"Experimental mathematical estimate: ~{days_remaining} days from latest observation "
            f"(around {est_date.isoformat()}) to reach target area."
        ),
        "trend_dates": proj_dates,
        "trend_areas": [round(v, 3) for v in proj_areas],
    }
