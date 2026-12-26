"""
WoundAI – Intelligent Wound Measurement and Healing Progress Tracking
Main Streamlit Application.

Run locally with:
    streamlit run app.py
"""

from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.charts import build_healing_progress_figure, build_redness_trend_figure
from src.database import (
    clear_synthetic_observations,
    delete_observation,
    get_all_observations,
    get_unique_wounds,
    get_wound_observations,
    init_db,
    save_observation,
)
from src.estimator import estimate_healing_timeline
from src.image_processing import (
    compute_wound_redness_score,
    create_overlay_image,
    draw_calibration_line,
    load_image_from_bytes,
    segment_wound_auto,
    segment_wound_manual_ellipse,
)
from src.measurements import (
    analyze_observation_history,
    calculate_percentage_reduction,
    compute_monitoring_status,
    generate_care_guidance,
    measure_wound,
)
from src.report_generator import generate_wound_pdf_report
from src.sample_data import (
    generate_controlled_followup_pair,
    generate_synthetic_wound_image,
    load_synthetic_demo_data,
)

# ---------------------------------------------------------------------------
# Page Configuration & Light Healthcare Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="WoundAI | Wound Measurement & Healing Tracker",
    page_icon="🩹",
    layout="wide",
    initial_sidebar_state="expanded",
)

LIGHT_HEALTHCARE_CSS = """
<style>
    /* Force clean light medical theme */
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .woundai-header {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0D9488;
        border-radius: 14px;
        padding: 1.15rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .woundai-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        line-height: 1.2;
    }
    .woundai-subtitle {
        font-size: 0.98rem;
        color: #0D9488;
        font-weight: 500;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.5rem;
    }
    .metric-card-lavender {
        background-color: #F5F3FF;
        border: 1px solid #DDD6FE;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.5rem;
    }
    .metric-card-blue {
        background-color: #F0F9FF;
        border: 1px solid #BAE6FD;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.5rem;
    }
    .metric-card-teal {
        background-color: #F0FDFA;
        border: 1px solid #99F6E4;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.25rem;
    }
    .badge-tech {
        display: inline-block;
        background-color: #EDE9FE;
        color: #5B21B6;
        border: 1px solid #DDD6FE;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .badge-synthetic {
        display: inline-block;
        background-color: #E0F2FE;
        color: #0369A1;
        border: 1px solid #BAE6FD;
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .disclaimer-box {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        font-size: 0.82rem;
        color: #475569;
        margin-top: 1.5rem;
    }
    div.stButton > button[kind="primary"] {
        background-color: #0D9488;
        border-color: #0D9488;
        color: #FFFFFF;
        border-radius: 10px;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #0F766E;
        border-color: #0F766E;
    }
</style>
"""
st.markdown(LIGHT_HEALTHCARE_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Initialize Database & Load Synthetic Demo Data on First Run
# ---------------------------------------------------------------------------
init_db()
if "demo_initialized" not in st.session_state:
    load_synthetic_demo_data(only_if_empty=True)
    st.session_state["demo_initialized"] = True

NAV_SECTIONS = [
    "Dashboard",
    "New Wound Analysis",
    "Healing Progress",
    "Image Comparison",
    "Reports and History",
]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"


def _render_metric_card(
    label: str,
    value: str,
    subtext: str = "",
    variant: str = "default",
) -> None:
    css_class = {
        "default": "metric-card",
        "lavender": "metric-card-lavender",
        "blue": "metric-card-blue",
        "teal": "metric-card-teal",
    }.get(variant, "metric-card")
    st.markdown(
        f"""
        <div class="{css_class}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_area(obs: Dict[str, Any]) -> str:
    if obs.get("calibrated") and obs.get("area_cm2") is not None:
        return f"{obs['area_cm2']:.2f} cm²"
    return f"{obs['area_px']:.0f} px²"


def _get_series_for_wound(observations: List[Dict[str, Any]]):
    """Return (dates, areas, unit_label) using cm² if all observations are calibrated, else px²."""
    all_calibrated = all(
        bool(o.get("calibrated")) and o.get("area_cm2") is not None for o in observations
    )
    unit_label = "cm²" if all_calibrated else "px²"
    dates = [str(o["observation_date"]) for o in observations]
    areas = [
        float(o["area_cm2"]) if all_calibrated else float(o["area_px"])
        for o in observations
    ]
    return dates, areas, unit_label


# ---------------------------------------------------------------------------
# Sidebar Navigation (Exactly 5 Main Sections)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🩹 WoundAI")
    st.caption("Educational Engineering Prototype")
    st.divider()

    selected_nav = st.radio(
        "Navigation",
        NAV_SECTIONS,
        index=NAV_SECTIONS.index(st.session_state["nav_page"]),
        label_visibility="collapsed",
    )
    st.session_state["nav_page"] = selected_nav

    st.divider()
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Medical Disclaimer</strong><br>
            WoundAI is an educational engineering prototype, not a clinically
            validated diagnostic tool. It does not diagnose infections or
            guarantee healing dates.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Global Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="woundai-header">
        <p class="woundai-title">🩹 WoundAI</p>
        <p class="woundai-subtitle">Intelligent Wound Measurement and Healing Progress Tracking</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# 1. DASHBOARD
# ===========================================================================
def render_dashboard() -> None:
    all_obs = get_all_observations()
    unique_wounds = get_unique_wounds()

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.subheader("Overview Dashboard")
        st.caption(
            "Track wound measurements, monitor healing trends, and start a new photograph analysis."
        )
    with top_right:
        if st.button("Analyse New Wound", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "New Wound Analysis"
            st.rerun()

    # Compute dashboard summary stats
    total_wounds = len(unique_wounds)
    total_observations = len(all_obs)

    latest_area_str = "—"
    latest_area_sub = "No observations yet"
    latest_change_str = "—"
    latest_change_sub = "Needs 2+ observations"

    if all_obs:
        latest_obs = all_obs[0]
        latest_area_str = _format_area(latest_obs)
        latest_area_sub = f"{latest_obs['patient_id']} · {latest_obs['wound_id']} ({latest_obs['observation_date']})"

        # Find percentage change for that latest wound
        wound_series = get_wound_observations(latest_obs["patient_id"], latest_obs["wound_id"])
        if len(wound_series) >= 2:
            _, areas, _ = _get_series_for_wound(wound_series)
            pct = calculate_percentage_reduction(areas[0], areas[-1])
            if pct is not None:
                if pct >= 0:
                    latest_change_str = f"-{pct:.1f}%"
                    latest_change_sub = "Area reduced vs initial"
                else:
                    latest_change_str = f"+{abs(pct):.1f}%"
                    latest_change_sub = "Area increased vs initial"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_metric_card("Total Wound Records", str(total_wounds), "Tracked wound IDs", "teal")
    with c2:
        _render_metric_card("Total Observations", str(total_observations), "Saved measurements", "blue")
    with c3:
        _render_metric_card("Latest Wound Area", latest_area_str, latest_area_sub, "lavender")
    with c4:
        _render_metric_card("Latest Area Change", latest_change_str, latest_change_sub, "default")

    st.markdown("<br>", unsafe_allow_html=True)

    if not all_obs:
        st.info("No wound observations recorded yet. Click **Analyse New Wound** or load synthetic demo data below.")
        if st.button("Load Synthetic Demo Data"):
            count = load_synthetic_demo_data(only_if_empty=False)
            st.success(f"Loaded {count} synthetic demo observations.")
            st.rerun()
        return

    left_col, right_col = st.columns([1.45, 1])

    with left_col:
        st.markdown("#### Healing Progress Overview")
        wound_options = [f"{w['patient_id']} | {w['wound_id']}" for w in unique_wounds]
        chosen = st.selectbox("Select wound to preview", wound_options, key="dash_wound_select")
        p_id, w_id = [s.strip() for s in chosen.split("|")]
        series = get_wound_observations(p_id, w_id)
        dates, areas, unit_label = _get_series_for_wound(series)
        fig = build_healing_progress_figure(
            dates=dates,
            areas=areas,
            unit_label=unit_label,
            title=f"{p_id} · {w_id} Area Trend",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right_col:
        st.markdown("#### Recent Analyses")
        recent_rows = []
        for obs in all_obs[:6]:
            red_val = f"{obs['redness_score']:.1f}" if obs.get("redness_score") is not None else "—"
            recent_rows.append(
                {
                    "Date": obs["observation_date"],
                    "Patient": obs["patient_id"],
                    "Wound": obs["wound_id"],
                    "Area": _format_area(obs),
                    "Redness": red_val,
                    "Status": obs.get("monitoring_status") or "—",
                    "Type": "Synthetic Demo" if obs.get("is_synthetic") else "User Upload",
                }
            )
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)


# ===========================================================================
# 2. NEW WOUND ANALYSIS
# ===========================================================================
def render_new_wound_analysis() -> None:
    st.subheader("New Wound Analysis")
    st.markdown(
        '<span class="badge-tech">Image Processing: OpenCV Local-Contrast & GrabCut Segmentation (Non-AI)</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Upload a wound photograph from any visible skin region (hands, arms, legs, feet, knees, etc.) "
        "or test with a synthetic sample image. OpenCV isolates the wound relative to local surrounding skin."
    )

    col_meta, col_upload = st.columns([1, 1.2])
    with col_meta:
        patient_id = st.text_input("Demo Patient ID", value="DEMO-P03")
        wound_id = st.text_input("Wound ID", value="WND-01")
        obs_date = st.date_input("Observation Date", value=date.today())
        wound_category = st.selectbox(
            "Wound Category (Optional)",
            ["Cut", "Abrasion", "Surgical wound", "Ulcer", "Other visible skin injury"],
        )

    with col_upload:
        input_mode = st.radio(
            "Image Input Option",
            ["Upload Wound Image", "Open Live Camera", "Synthetic Sample (Testing)"],
            horizontal=True,
        )
        uploaded_file = None
        camera_file = None
        if input_mode == "Upload Wound Image":
            uploaded_file = st.file_uploader(
                "Upload Wound Photograph (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
            )
            st.session_state.pop("sample_test_img", None)
        elif input_mode == "Open Live Camera":
            camera_file = st.camera_input(
                "Capture wound photograph on skin using your camera"
            )
            st.session_state.pop("sample_test_img", None)
        else:
            sample_size = st.slider("Synthetic sample wound radius (px)", 30, 95, 65)
            st.session_state["sample_test_img"] = generate_synthetic_wound_image(
                rx=sample_size, ry=int(sample_size * 0.72), seed=305
            )

    rgb_image = None
    is_synthetic_upload = False

    active_file = uploaded_file if uploaded_file is not None else camera_file
    if active_file is not None:
        try:
            rgb_image = load_image_from_bytes(active_file.getvalue())
        except ValueError as err:
            st.error(str(err))
            return
    elif input_mode == "Synthetic Sample (Testing)" and "sample_test_img" in st.session_state:
        rgb_image = st.session_state["sample_test_img"]
        is_synthetic_upload = True
        st.info("Using a **SYNTHETIC** sample image (includes a 2.0 cm / 80 px reference bar).")

    if rgb_image is None:
        st.info("Please upload a wound photograph, capture one with the live camera, or select the synthetic sample.")
        return

    img_h, img_w = rgb_image.shape[:2]

    st.divider()
    st.markdown("#### Wound Detection & Boundary Segmentation")

    seg_col1, seg_col2 = st.columns([1, 2])
    with seg_col1:
        seg_mode = st.radio(
            "Segmentation Mode",
            ["Automatic (OpenCV)", "Manual Boundary Correction"],
        )
        overlay_choice = st.radio("Highlight Color", ["Soft Teal", "Soft Coral"], horizontal=True)
        overlay_rgb = (20, 184, 166) if overlay_choice == "Soft Teal" else (244, 114, 114)

        if seg_mode == "Automatic (OpenCV)":
            sensitivity = st.slider(
                "Detection Sensitivity",
                min_value=10,
                max_value=90,
                value=52,
                help="Increase if the wound is pale; decrease if surrounding skin is selected.",
            )
            use_roi = st.checkbox("Restrict search to a Region of Interest (ROI)", value=False)
            roi_box = None
            if use_roi:
                rx1 = st.slider("ROI Left (%)", 0, 80, 15)
                rx2 = st.slider("ROI Right (%)", 20, 100, 85)
                ry1 = st.slider("ROI Top (%)", 0, 80, 15)
                ry2 = st.slider("ROI Bottom (%)", 20, 100, 85)
                if rx2 > rx1 and ry2 > ry1:
                    roi_box = (
                        int(rx1 / 100.0 * img_w),
                        int(ry1 / 100.0 * img_h),
                        int(rx2 / 100.0 * img_w),
                        int(ry2 / 100.0 * img_h),
                    )
            seg_result = segment_wound_auto(rgb_image, sensitivity=sensitivity, roi_box=roi_box)
        else:
            st.caption("Adjust the elliptical boundary to match the visible wound:")
            cx_pct = st.slider("Center X (%)", 5, 95, 50)
            cy_pct = st.slider("Center Y (%)", 5, 95, 50)
            w_pct = st.slider("Width (%)", 4, 85, 32)
            h_pct = st.slider("Height (%)", 4, 85, 28)
            angle_deg = st.slider("Rotation Angle (°)", -90, 90, 0)
            seg_result = segment_wound_manual_ellipse(
                rgb_image, cx_pct, cy_pct, w_pct, h_pct, angle_deg
            )

    processed_rgb = create_overlay_image(
        rgb_image,
        seg_result["mask"],
        contour=seg_result["contour"],
        overlay_color=overlay_rgb,
    )

    with seg_col2:
        img_c1, img_c2 = st.columns(2)
        with img_c1:
            st.image(rgb_image, caption="Original Photograph", use_container_width=True)
        with img_c2:
            st.image(processed_rgb, caption=f"Segmented Boundary ({seg_mode})", use_container_width=True)

        if seg_result.get("confidence_score") is not None:
            conf_pct = int(round(float(seg_result["confidence_score"]) * 100))
            st.caption(f"Segmentation Confidence Score: **{conf_pct}%** ({seg_result['method']})")

        if seg_result.get("error"):
            st.error(seg_result["error"])
        elif seg_result["warning"]:
            st.warning(seg_result["warning"])

    # Calibration section
    st.divider()
    st.markdown("#### Optional Physical Calibration (Reference Object)")
    enable_cal = st.checkbox(
        "Calibrate using a reference object visible in the photograph (e.g., ruler or coin)",
        value=is_synthetic_upload,
    )
    ref_cm = None
    ref_px = None
    if enable_cal:
        cal_c1, cal_c2 = st.columns([1, 1.3])
        with cal_c1:
            ref_cm = st.number_input(
                "Known length of reference object (cm)",
                min_value=0.1,
                max_value=50.0,
                value=2.0,
                step=0.5,
            )
            default_x1, default_y1 = (7, 93) if is_synthetic_upload else (10, 85)
            default_x2, default_y2 = (24, 93) if is_synthetic_upload else (35, 85)
            x1_p = st.slider("Line Start X (%)", 0, 100, default_x1)
            y1_p = st.slider("Line Start Y (%)", 0, 100, default_y1)
            x2_p = st.slider("Line End X (%)", 0, 100, default_x2)
            y2_p = st.slider("Line End Y (%)", 0, 100, default_y2)
            cal_img, measured_line_px = draw_calibration_line(rgb_image, x1_p, y1_p, x2_p, y2_p)
            ref_px = st.number_input(
                "Reference length in pixels",
                min_value=1.0,
                max_value=5000.0,
                value=max(1.0, round(measured_line_px, 1)),
                step=1.0,
            )
        with cal_c2:
            st.image(
                cal_img,
                caption=f"Calibration Line Preview (~{measured_line_px:.1f} px)",
                use_container_width=True,
            )

    # Measurements
    st.divider()
    st.markdown("#### Wound Measurements")

    has_valid_mask = seg_result["contour"] is not None and np.count_nonzero(seg_result["mask"]) > 0
    if not has_valid_mask:
        st.error(
            "No valid wound boundary is currently detected. "
            "Use **Manual Boundary Correction** or adjust sensitivity before saving."
        )
        return

    red_info = compute_wound_redness_score(rgb_image, seg_result["mask"])
    meas = measure_wound(
        seg_result["mask"],
        contour=seg_result["contour"],
        reference_cm=ref_cm if enable_cal else None,
        reference_px=ref_px if enable_cal else None,
        confident=bool(seg_result.get("confident", True)),
        uncertainty_note=seg_result.get("warning"),
        redness_score=float(red_info["redness_score"]),
        quality_warning=red_info.get("quality_warning"),
    )

    # Compare against prior observations of the same wound (if any) for monitoring status
    existing_series = (
        get_wound_observations(patient_id.strip(), wound_id.strip())
        if patient_id.strip() and wound_id.strip()
        else []
    )
    pct_vs_init = None
    red_vs_prev = None
    if existing_series:
        init_area_px = float(existing_series[0]["area_px"])
        pct_vs_init = calculate_percentage_reduction(init_area_px, float(meas["area_px"]))
        prev_red = existing_series[-1].get("redness_score")
        if prev_red is not None:
            red_vs_prev = float(red_info["redness_score"]) - float(prev_red)

    mon = compute_monitoring_status(
        area_pct_reduction=pct_vs_init,
        redness_score=float(red_info["redness_score"]),
        redness_change=red_vs_prev,
        uncertain=bool(meas.get("uncertain")),
    )

    if meas.get("uncertain"):
        st.warning(
            "**Uncertain Measurement:** Automatic segmentation confidence is low. "
            "Please verify the boundary or switch to **Manual Boundary Correction**."
        )
    if red_info.get("quality_warning"):
        st.warning(str(red_info["quality_warning"]))

    st.markdown("##### Combined Wound Monitoring Indicator (Non-Diagnostic)")
    ind1, ind2, ind3 = st.columns(3)
    with ind1:
        area_disp = f"{meas['area_cm2']:.2f} cm²" if meas["calibrated"] else f"{meas['area_px']:.0f} px²"
        _render_metric_card("1. Measured Wound Area", area_disp, "Physical/pixel mask area", "teal")
    with ind2:
        red_sub = (
            f"{red_info['redness_label']} · "
            f"Int {red_info.get('intensity_score', 0):.0f} | "
            f"Cov {red_info.get('coverage_pct', 0):.0f}% | "
            f"Ctr {red_info.get('contrast_score', 0):.0f}"
        )
        _render_metric_card(
            "2. Redness Score (0–100)",
            f"{red_info['redness_score']:.1f} / 100",
            red_sub,
            "lavender",
        )
    with ind3:
        _render_metric_card(
            "3. Monitoring Status",
            mon["status"],
            mon["reason"],
            "blue",
        )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        val = f"{meas['area_cm2']:.2f} cm²" if meas["calibrated"] else f"{meas['area_px']:.0f} px²"
        sub = f"{meas['area_px']:.0f} px²" if meas["calibrated"] else "Pixels² (uncalibrated)"
        _render_metric_card("Wound Area", val, sub, "teal")
    with m2:
        val = f"{meas['perimeter_cm']:.2f} cm" if meas["calibrated"] else f"{meas['perimeter_px']:.1f} px"
        sub = f"{meas['perimeter_px']:.1f} px" if meas["calibrated"] else "Pixels (uncalibrated)"
        _render_metric_card("Perimeter", val, sub, "blue")
    with m3:
        val = f"{meas['width_cm']:.2f} cm" if meas["calibrated"] else f"{meas['width_px']:.0f} px"
        sub = f"{meas['width_px']:.0f} px" if meas["calibrated"] else "Pixels (uncalibrated)"
        _render_metric_card("Max Width", val, sub, "lavender")
    with m4:
        val = f"{meas['height_cm']:.2f} cm" if meas["calibrated"] else f"{meas['height_px']:.0f} px"
        sub = f"{meas['height_px']:.0f} px" if meas["calibrated"] else "Pixels (uncalibrated)"
        _render_metric_card("Max Height", val, sub, "default")

    st.markdown("<br>", unsafe_allow_html=True)
    save_disabled = not patient_id.strip() or not wound_id.strip()
    if st.button("Save Observation to History", type="primary", disabled=save_disabled):
        rec_id = save_observation(
            patient_id=patient_id,
            wound_id=wound_id,
            observation_date=obs_date.isoformat(),
            wound_category=wound_category,
            measurements=meas,
            original_rgb=rgb_image,
            processed_rgb=processed_rgb,
            segmentation_method=str(seg_result["method"]),
            is_synthetic=is_synthetic_upload,
            monitoring_status=mon["status"],
        )
        st.success(
            f"Saved Observation #{rec_id} for **{patient_id} | {wound_id}** on **{obs_date.isoformat()}**."
        )


# ===========================================================================
# 3. HEALING PROGRESS
# ===========================================================================
def render_healing_progress() -> None:
    st.subheader("Healing Progress & Experimental Timeline")
    unique_wounds = get_unique_wounds()
    if not unique_wounds:
        st.info("No wound records found. Analyse a wound first.")
        return

    options = [f"{w['patient_id']} | {w['wound_id']}" for w in unique_wounds]
    chosen = st.selectbox("Select Patient & Wound", options)
    p_id, w_id = [s.strip() for s in chosen.split("|")]
    observations = get_wound_observations(p_id, w_id)

    if any(o.get("is_synthetic") for o in observations):
        st.markdown(
            '<span class="badge-synthetic">SYNTHETIC DEMONSTRATION DATA</span>',
            unsafe_allow_html=True,
        )

    dates, areas, unit_label = _get_series_for_wound(observations)
    redness_scores = [o.get("redness_score") for o in observations]
    initial_area = areas[0]
    latest_area = areas[-1]
    pct_reduction = calculate_percentage_reduction(initial_area, latest_area)

    valid_red = [float(r) for r in redness_scores if r is not None]
    latest_red = valid_red[-1] if valid_red else None
    red_change = round(valid_red[-1] - valid_red[0], 1) if len(valid_red) >= 2 else None

    mon_analysis = analyze_observation_history(observations)
    guidance = generate_care_guidance(mon_analysis)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        prev_txt = (
            f"{mon_analysis['prev_area']:.2f} {unit_label}"
            if mon_analysis["prev_area"] is not None
            else f"{initial_area:.2f} {unit_label}"
        )
        prev_sub = "Previous obs." if mon_analysis["prev_area"] is not None else dates[0]
        _render_metric_card("Previous / Initial Area", prev_txt, prev_sub, "blue")
    with c2:
        _render_metric_card("Current Wound Area", f"{latest_area:.2f} {unit_label}", dates[-1], "teal")
    with c3:
        chg = mon_analysis.get("area_change_pct")
        if chg is None:
            _render_metric_card("Area Change", "—", "Needs 2+ obs.", "default")
        elif chg <= 0:
            _render_metric_card("Area Change (vs Prev)", f"{chg:+.1f}%", "Area decreased", "lavender")
        else:
            _render_metric_card("Area Change (vs Prev)", f"{chg:+.1f}%", "Area increased", "default")
    with c4:
        if latest_red is not None:
            r_chg = mon_analysis.get("redness_change_pct")
            chg_txt = f"{r_chg:+.1f}% vs prev" if r_chg is not None else "Single reading"
            _render_metric_card("Redness Score (0–100)", f"{latest_red:.1f} / 100", chg_txt, "lavender")
        else:
            _render_metric_card("Redness Score", "—", "Not recorded", "default")
    with c5:
        _render_metric_card(
            "Monitoring Status",
            mon_analysis["status"],
            f"Confidence: {mon_analysis['confidence']}",
            "default",
        )

    # Prominent Monitoring Summary & Recommended Care and Next Steps
    status_val = mon_analysis["status"]
    if status_val in ("NEEDS ATTENTION", "MIXED TREND"):
        st.warning(f"**{status_val}** — {mon_analysis['summary']}")
    elif status_val == "IMPROVING TREND":
        st.success(f"**{status_val}** — {mon_analysis['summary']}")
    else:
        st.info(f"**{status_val}** — {mon_analysis['summary']}")

    with st.expander(f"📋 {guidance['heading']} ({status_val})", expanded=True):
        st.write(guidance["explanation"])
        for step_item in guidance["next_steps"]:
            st.markdown(f"- {step_item}")
        st.caption(guidance["disclaimer"])

    st.divider()
    st.markdown("#### Experimental Healing Time Estimator (Cases A / B / C)")
    st.markdown(
        '<span class="badge-tech">Mathematical Model: Linear Trend Regression (Experimental)</span>',
        unsafe_allow_html=True,
    )

    est_col1, est_col2 = st.columns([1, 2])
    with est_col1:
        target_area = st.number_input(
            f"Target wound area ({unit_label})",
            min_value=0.0,
            max_value=float(max(areas) * 2.0),
            value=0.0,
            step=0.25 if unit_label == "cm²" else 50.0,
        )

    est = estimate_healing_timeline(
        dates=dates,
        areas=areas,
        target_area=target_area,
        redness_scores=redness_scores,
    )

    with est_col2:
        st.write(f"**Confidence Level:** `{est.get('confidence_label', 'Experimental')}`")
        if est["avg_daily_change"] is not None:
            st.write(
                f"**Observed average daily area change:** `{est['avg_daily_change']:+.3f} {unit_label}/day`"
            )
        if est.get("redness_change") is not None:
            st.write(
                f"**Redness score change (initial → latest):** `{est['redness_change']:+.1f} pts`"
            )
        if est["reliable"]:
            if est.get("case") == "CASE_B_TWO":
                st.warning(est["message"])
            else:
                st.success(est["message"])
        else:
            st.info(est["message"])
        st.caption(
            "Disclaimer: Any projected date is an experimental mathematical extrapolation, "
            "NOT a clinically validated healing date."
        )

    g1, g2 = st.columns(2)
    with g1:
        fig = build_healing_progress_figure(
            dates=dates,
            areas=areas,
            unit_label=unit_label,
            trend_dates=est.get("trend_dates"),
            trend_areas=est.get("trend_areas"),
            title=f"Wound Area vs Time — {p_id} | {w_id}",
        )
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        if valid_red:
            red_fig = build_redness_trend_figure(
                dates=dates,
                redness_scores=redness_scores,
                title=f"Redness Score vs Time — {p_id} | {w_id}",
            )
            st.plotly_chart(red_fig, use_container_width=True)
        else:
            st.info("No redness scores recorded for this wound yet.")


# ===========================================================================
# 4. IMAGE COMPARISON
# ===========================================================================
def render_image_comparison() -> None:
    st.subheader("Initial vs Follow-up Image Comparison")
    comp_mode = st.radio(
        "Comparison Source",
        ["Compare Saved Observations", "Upload Initial & Follow-up Pair"],
        horizontal=True,
    )

    if comp_mode == "Upload Initial & Follow-up Pair":
        st.caption(
            "Upload an initial photograph and a follow-up photograph of the same wound, "
            "or load the controlled synthetic ~50% area reduction pair for demonstration."
        )
        up1, up2 = st.columns(2)
        with up1:
            init_file = st.file_uploader(
                "Upload Initial Wound Photograph",
                type=["jpg", "jpeg", "png"],
                key="comp_init_upload",
            )
        with up2:
            follow_file = st.file_uploader(
                "Upload Follow-up Wound Photograph",
                type=["jpg", "jpeg", "png"],
                key="comp_follow_upload",
            )

        use_ctrl_pair = st.checkbox(
            "Use Controlled Synthetic ~50% Reduction Demo Pair (Not Real Clinical Data)",
            value=(init_file is None and follow_file is None),
        )
        sensitivity = st.slider("Segmentation Sensitivity", 10, 90, 52, key="comp_sens")

        if init_file is not None and follow_file is not None:
            try:
                init_rgb = load_image_from_bytes(init_file.getvalue())
                follow_rgb = load_image_from_bytes(follow_file.getvalue())
            except ValueError as err:
                st.error(str(err))
                return
        elif use_ctrl_pair:
            init_rgb, follow_rgb = generate_controlled_followup_pair()
            st.markdown(
                '<span class="badge-synthetic">SYNTHETIC DEMONSTRATION PAIR (NOT REAL CLINICAL DATA)</span>',
                unsafe_allow_html=True,
            )
        else:
            st.info("Upload both an initial and follow-up photograph above, or enable the synthetic demo pair.")
            return

        seg_init = segment_wound_auto(init_rgb, sensitivity=sensitivity)
        seg_follow = segment_wound_auto(follow_rgb, sensitivity=sensitivity)

        ov_init = create_overlay_image(init_rgb, seg_init["mask"], seg_init["contour"])
        ov_follow = create_overlay_image(follow_rgb, seg_follow["mask"], seg_follow["contour"])

        red_init = compute_wound_redness_score(init_rgb, seg_init["mask"])
        red_follow = compute_wound_redness_score(follow_rgb, seg_follow["mask"])

        m_init = measure_wound(
            seg_init["mask"],
            seg_init["contour"],
            confident=bool(seg_init.get("confident", True)),
            uncertainty_note=seg_init.get("warning"),
            redness_score=float(red_init["redness_score"]),
        )
        m_follow = measure_wound(
            seg_follow["mask"],
            seg_follow["contour"],
            confident=bool(seg_follow.get("confident", True)),
            uncertainty_note=seg_follow.get("warning"),
            redness_score=float(red_follow["redness_score"]),
        )

        b_area = float(m_init["area_px"])
        a_area = float(m_follow["area_px"])
        pct = calculate_percentage_reduction(b_area, a_area)
        r_diff = round(float(red_follow["redness_score"]) - float(red_init["redness_score"]), 1)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_metric_card(
                "Initial Wound Area",
                f"{b_area:.0f} px²",
                f"Redness: {red_init['redness_score']:.1f}/100",
                "blue",
            )
        with c2:
            _render_metric_card(
                "Follow-up Wound Area",
                f"{a_area:.0f} px²",
                f"Redness: {red_follow['redness_score']:.1f}/100",
                "teal",
            )
        with c3:
            if pct is None:
                _render_metric_card("Percentage Change", "—", "Initial area is 0", "default")
            elif pct >= 0:
                _render_metric_card("Area Reduction", f"{pct:.1f}%", "Geometric surface area decrease", "lavender")
            else:
                _render_metric_card("Area Increase", f"+{abs(pct):.1f}%", "Geometric surface area increase", "default")
        with c4:
            _render_metric_card("Redness Change", f"{r_diff:+.1f} pts", "Follow-up vs initial", "default")

        if m_init["uncertain"] or m_follow["uncertain"]:
            st.warning(
                "One or both segmentations have low confidence. Verify the boundaries below before relying on the percentage change."
            )

        st.info(
            "**Note:** Surface area percentage reduction (`((Initial - Current) / Initial) × 100`) is a "
            "geometric measurement only. For example, a 50% area reduction does **not** mean the wound is "
            "medically healed by 50%."
        )

        col_l, col_r = st.columns(2)
        with col_l:
            st.image(init_rgb, caption="Initial Photograph (Original)", use_container_width=True)
            st.image(ov_init, caption=f"Initial Segmented Boundary ({b_area:.0f} px²)", use_container_width=True)
        with col_r:
            st.image(follow_rgb, caption="Follow-up Photograph (Original)", use_container_width=True)
            st.image(ov_follow, caption=f"Follow-up Segmented Boundary ({a_area:.0f} px²)", use_container_width=True)
        return

    unique_wounds = get_unique_wounds()
    if not unique_wounds:
        st.info("No wound records available for comparison.")
        return

    options = [f"{w['patient_id']} | {w['wound_id']}" for w in unique_wounds]
    chosen = st.selectbox("Select Wound", options, key="comp_wound_select")
    p_id, w_id = [s.strip() for s in chosen.split("|")]
    observations = get_wound_observations(p_id, w_id)

    if len(observations) < 2:
        st.info("At least 2 observations for the same wound are needed to compare Before & After images.")
        return

    labels = [f"#{o['id']} — {o['observation_date']} ({_format_area(o)})" for o in observations]
    s1, s2 = st.columns(2)
    with s1:
        before_idx = st.selectbox("Before Observation", range(len(observations)), index=0, format_func=lambda i: labels[i])
    with s2:
        after_idx = st.selectbox(
            "After Observation",
            range(len(observations)),
            index=len(observations) - 1,
            format_func=lambda i: labels[i],
        )

    before_obs = observations[before_idx]
    after_obs = observations[after_idx]

    both_cal = (
        bool(before_obs.get("calibrated"))
        and bool(after_obs.get("calibrated"))
        and before_obs.get("area_cm2") is not None
        and after_obs.get("area_cm2") is not None
    )
    unit = "cm²" if both_cal else "px²"
    b_area = float(before_obs["area_cm2"]) if both_cal else float(before_obs["area_px"])
    a_area = float(after_obs["area_cm2"]) if both_cal else float(after_obs["area_px"])
    pct = calculate_percentage_reduction(b_area, a_area)

    m1, m2, m3 = st.columns(3)
    with m1:
        _render_metric_card("Initial (Before) Area", f"{b_area:.2f} {unit}", before_obs["observation_date"], "blue")
    with m2:
        _render_metric_card("Latest (After) Area", f"{a_area:.2f} {unit}", after_obs["observation_date"], "teal")
    with m3:
        if pct is None:
            _render_metric_card("Percentage Change", "—", "", "default")
        elif pct >= 0:
            _render_metric_card("Percentage Reduction", f"{pct:.1f}%", "Area decreased", "lavender")
        else:
            _render_metric_card("Percentage Increase", f"+{abs(pct):.1f}%", "Area increased", "default")

    st.markdown("#### Original Photographs")
    img1, img2 = st.columns(2)
    with img1:
        if Path(before_obs["original_image_path"]).exists():
            st.image(
                Image.open(before_obs["original_image_path"]),
                caption=f"Before ({before_obs['observation_date']})",
                use_container_width=True,
            )
    with img2:
        if Path(after_obs["original_image_path"]).exists():
            st.image(
                Image.open(after_obs["original_image_path"]),
                caption=f"After ({after_obs['observation_date']})",
                use_container_width=True,
            )

    st.markdown("#### Detected Wound Boundaries")
    ov1, ov2 = st.columns(2)
    with ov1:
        if Path(before_obs["processed_image_path"]).exists():
            st.image(
                Image.open(before_obs["processed_image_path"]),
                caption=f"Before Boundary ({b_area:.2f} {unit})",
                use_container_width=True,
            )
    with ov2:
        if Path(after_obs["processed_image_path"]).exists():
            st.image(
                Image.open(after_obs["processed_image_path"]),
                caption=f"After Boundary ({a_area:.2f} {unit})",
                use_container_width=True,
            )


# ===========================================================================
# 5. REPORTS AND HISTORY
# ===========================================================================
def render_reports_and_history() -> None:
    st.subheader("PDF Reports & Observation History")
    unique_wounds = get_unique_wounds()
    all_obs = get_all_observations()

    if unique_wounds:
        st.markdown("#### Download Wound PDF Report")
        options = [f"{w['patient_id']} | {w['wound_id']}" for w in unique_wounds]
        chosen = st.selectbox("Select Wound for PDF Report", options, key="pdf_wound_select")
        p_id, w_id = [s.strip() for s in chosen.split("|")]
        series = get_wound_observations(p_id, w_id)
        dates, areas, _ = _get_series_for_wound(series)
        est = estimate_healing_timeline(dates=dates, areas=areas, target_area=0.0)

        pdf_bytes = generate_wound_pdf_report(
            patient_id=p_id,
            wound_id=w_id,
            observations=series,
            estimator_result=est,
        )
        st.download_button(
            label=f"Download PDF Report ({p_id} - {w_id})",
            data=pdf_bytes,
            file_name=f"WoundAI_Report_{p_id}_{w_id}.pdf",
            mime="application/pdf",
            type="primary",
        )

    st.divider()
    st.markdown("#### Stored Observation History")
    if all_obs:
        table_rows = []
        for o in all_obs:
            table_rows.append(
                {
                    "ID": o["id"],
                    "Date": o["observation_date"],
                    "Patient ID": o["patient_id"],
                    "Wound ID": o["wound_id"],
                    "Category": o["wound_category"] or "—",
                    "Area (px²)": round(o["area_px"], 1),
                    "Area (cm²)": round(o["area_cm2"], 2) if o["area_cm2"] is not None else None,
                    "Redness (0-100)": round(o["redness_score"], 1) if o.get("redness_score") is not None else None,
                    "Status": o.get("monitoring_status") or "—",
                    "Method": o["segmentation_method"],
                    "Data Type": "Synthetic Demo" if o.get("is_synthetic") else "User",
                }
            )
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        del_c1, del_c2, del_c3 = st.columns([1, 1, 1.5])
        with del_c1:
            del_id = st.number_input("Observation ID to delete", min_value=1, step=1, value=all_obs[0]["id"])
            if st.button("Delete Selected Record"):
                if delete_observation(int(del_id)):
                    st.success(f"Deleted observation #{int(del_id)}.")
                    st.rerun()
                else:
                    st.error("Observation ID not found.")
        with del_c2:
            if st.button("Clear Synthetic Demo Data"):
                removed = clear_synthetic_observations()
                st.success(f"Removed {removed} synthetic demo records.")
                st.rerun()
        with del_c3:
            if st.button("Reload Synthetic Demo Data"):
                added = load_synthetic_demo_data(only_if_empty=False)
                st.success(f"Added {added} synthetic demo records.")
                st.rerun()
    else:
        st.info("No observations in the database.")
        if st.button("Load Synthetic Demo Data"):
            added = load_synthetic_demo_data(only_if_empty=False)
            st.success(f"Added {added} synthetic demo records.")
            st.rerun()

    st.divider()
    with st.expander("How WoundAI Works (Image Processing vs Mathematical Estimation)"):
        st.markdown(
            """
            - **Image Processing (OpenCV):** Wound segmentation uses classical computer vision
              (gray-world lighting balance, CLAHE lightness normalization, local skin-relative
              LAB/HSV anomaly scoring, contour ranking, and GrabCut boundary refinement). It does
              **not** claim to be a clinically validated deep learning model, and users can always
              switch to Manual Elliptical Boundary Correction.
            - **Geometry & Calibration (NumPy + OpenCV):** Area is counted in mask pixels (`px²`),
              perimeter via `cv2.arcLength`, and width/height via `cv2.boundingRect`. When a
              reference object length in cm and pixels is provided, values are scaled to `cm` and `cm²`.
            - **Healing Estimator (Mathematical):** Uses simple linear regression (`numpy.polyfit`)
              on recorded area-over-time points to compute an experimental daily rate and projected
              trend line when at least 3 consistent observations exist.
            """
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if selected_nav == "Dashboard":
    render_dashboard()
elif selected_nav == "New Wound Analysis":
    render_new_wound_analysis()
elif selected_nav == "Healing Progress":
    render_healing_progress()
elif selected_nav == "Image Comparison":
    render_image_comparison()
elif selected_nav == "Reports and History":
    render_reports_and_history()
