"""
PDF Report Generation Module for WoundAI.

Uses fpdf2 and Pillow to build a clean, light-themed medical-style
educational engineering report containing patient/wound metadata,
measurements, healing progress graph, original & processed images,
experimental timeline, and medical disclaimer.
"""

import os
import tempfile
from typing import Any, Dict, List, Optional

from fpdf import FPDF

from src.charts import render_chart_image_pil
from src.measurements import calculate_percentage_reduction


def _latin_safe(text: str) -> str:
    """Ensure text is compatible with standard PDF Helvetica (Latin-1) font."""
    replacements = {
        "²": "^2",
        "–": "-",
        "—": "-",
        "×": "x",
        "•": "-",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def generate_wound_pdf_report(
    patient_id: str,
    wound_id: str,
    observations: List[Dict[str, Any]],
    estimator_result: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Generate a PDF report for all observations of a single wound and return
    the PDF bytes ready for download in Streamlit.
    """
    if not observations:
        raise ValueError("Cannot generate a PDF report with zero observations.")

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header banner (soft lavender / light blue feel)
    pdf.set_fill_color(241, 245, 249)
    pdf.rect(10, 10, 190, 24, style="F")
    pdf.set_xy(14, 13)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, _latin_safe("WoundAI - Wound Measurement & Healing Report"), ln=True)

    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(13, 148, 136)
    pdf.cell(0, 6, _latin_safe("Intelligent Wound Measurement and Healing Progress Tracking"), ln=True)
    pdf.ln(6)

    # Patient & Wound metadata
    is_synthetic = any(obs.get("is_synthetic") for obs in observations)
    category = observations[-1].get("wound_category") or "Unspecified"
    all_calibrated = all(bool(obs.get("calibrated")) and obs.get("area_cm2") is not None for obs in observations)
    unit_label = "cm^2" if all_calibrated else "px^2"

    areas = [float(obs["area_cm2"]) if all_calibrated else float(obs["area_px"]) for obs in observations]
    dates = [str(obs["observation_date"]) for obs in observations]
    initial_area = areas[0]
    latest_area = areas[-1]
    pct_reduction = calculate_percentage_reduction(initial_area, latest_area)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _latin_safe("1. Wound Summary"), ln=True)
    pdf.set_font("Helvetica", "", 10)

    summary_lines = [
        f"Demo Patient ID: {patient_id}    |    Wound ID: {wound_id}    |    Category: {category}",
        f"Observations Recorded: {len(observations)}    |    Date Range: {dates[0]} to {dates[-1]}",
        f"Initial Area: {initial_area:.2f} {unit_label}    |    Latest Area: {latest_area:.2f} {unit_label}",
        (
            f"Percentage Area Reduction: {pct_reduction:.2f}%"
            if pct_reduction is not None
            else "Percentage Area Reduction: N/A"
        ),
    ]
    latest_redness = observations[-1].get("redness_score")
    latest_status = observations[-1].get("monitoring_status")
    if latest_redness is not None or latest_status:
        red_str = f"{latest_redness:.1f}/100" if latest_redness is not None else "N/A"
        stat_str = latest_status or "N/A"
        summary_lines.append(f"Latest Redness Score: {red_str}    |    Monitoring Status: {stat_str}")
    if is_synthetic:
        summary_lines.append("Note: Contains SYNTHETIC DEMONSTRATION DATA (not real patient records).")

    for line in summary_lines:
        pdf.cell(0, 5.5, _latin_safe(line), ln=True)

    if estimator_result:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _latin_safe("Experimental Mathematical Healing Timeline:"), ln=True)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(0, 5, _latin_safe(str(estimator_result.get("message", ""))))

    # Embed Healing Progress Chart
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _latin_safe("2. Healing Progress Graph"), ln=True)

    trend_dates = estimator_result.get("trend_dates") if estimator_result else None
    trend_areas = estimator_result.get("trend_areas") if estimator_result else None
    chart_img = render_chart_image_pil(
        dates=dates,
        areas=areas,
        unit_label=unit_label,
        trend_dates=trend_dates,
        trend_areas=trend_areas,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        chart_path = os.path.join(tmpdir, "chart.png")
        chart_img.save(chart_path, format="PNG")
        pdf.image(chart_path, x=12, w=186)

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _latin_safe("3. Observation Details & Photographs"), ln=True)

    for idx, obs in enumerate(observations, start=1):
        if pdf.get_y() > 215:
            pdf.add_page()

        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(13, 148, 136)
        pdf.cell(
            0,
            6,
            _latin_safe(f"Observation #{idx} - Date: {obs['observation_date']}"),
            ln=True,
        )
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "", 9)

        px_line = (
            f"Pixels -> Area: {obs['area_px']:.1f} px^2 | "
            f"Perimeter: {obs['perimeter_px']:.1f} px | "
            f"Max W x H: {obs['width_px']:.0f} x {obs['height_px']:.0f} px"
        )
        pdf.cell(0, 5, _latin_safe(px_line), ln=True)

        if obs.get("calibrated") and obs.get("area_cm2") is not None:
            cm_line = (
                f"Calibrated -> Area: {obs['area_cm2']:.2f} cm^2 | "
                f"Perimeter: {obs['perimeter_cm']:.2f} cm | "
                f"Max W x H: {obs['width_cm']:.2f} x {obs['height_cm']:.2f} cm"
            )
            pdf.cell(0, 5, _latin_safe(cm_line), ln=True)

        if obs.get("redness_score") is not None or obs.get("monitoring_status"):
            r_val = f"{obs['redness_score']:.1f}/100" if obs.get("redness_score") is not None else "N/A"
            m_val = obs.get("monitoring_status") or "N/A"
            pdf.cell(0, 5, _latin_safe(f"Redness Score: {r_val}   |   Status: {m_val}"), ln=True)

        orig_path = obs.get("original_image_path", "")
        proc_path = obs.get("processed_image_path", "")
        y_img = pdf.get_y() + 1
        img_w = 62
        img_h = 46

        if orig_path and os.path.exists(orig_path):
            pdf.image(orig_path, x=14, y=y_img, w=img_w, h=img_h)
        if proc_path and os.path.exists(proc_path):
            pdf.image(proc_path, x=82, y=y_img, w=img_w, h=img_h)

        pdf.set_y(y_img + img_h + 2)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 4, _latin_safe("Left: Original Photograph   |   Right: Segmented Boundary Overlay"), ln=True)
        pdf.ln(3)

    # Medical Disclaimer
    if pdf.get_y() > 250:
        pdf.add_page()
    pdf.ln(4)
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, _latin_safe("MEDICAL DISCLAIMER"), ln=True)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(71, 85, 105)
    pdf.multi_cell(
        0,
        4.5,
        _latin_safe(
            "WoundAI is an educational engineering prototype and is NOT a clinically validated "
            "diagnostic or medical decision-making system. It does not diagnose infections or "
            "guarantee healing dates. All measurements and timelines are experimental and depend "
            "on image quality, lighting, camera angle, calibration, and segmentation accuracy."
        ),
    )

    return bytes(pdf.output())
