"""Unit tests for WoundAI core modules."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from src.charts import build_healing_progress_figure, render_chart_image_pil
from src.database import (
    delete_observation,
    get_all_observations,
    get_wound_observations,
    init_db,
    save_observation,
)
from src.estimator import estimate_healing_timeline
from src.image_processing import (
    create_overlay_image,
    load_image_from_bytes,
    segment_wound_auto,
    segment_wound_manual_ellipse,
)
from src.measurements import calculate_percentage_reduction, measure_wound
from src.report_generator import generate_wound_pdf_report
from src.sample_data import generate_synthetic_wound_image, load_synthetic_demo_data


def test_invalid_image_upload_raises_value_error():
    try:
        load_image_from_bytes(b"not-a-valid-image")
        assert False, "Expected ValueError for invalid image bytes"
    except ValueError as exc:
        assert "Invalid or corrupted" in str(exc)


def test_valid_image_upload_and_auto_segmentation():
    synth = generate_synthetic_wound_image(rx=70, ry=50, seed=11)
    buf = BytesIO()
    Image.fromarray(synth).save(buf, format="PNG")
    loaded = load_image_from_bytes(buf.getvalue())
    assert loaded.shape == synth.shape

    seg = segment_wound_auto(loaded, sensitivity=52)
    assert seg["contour"] is not None
    assert np.count_nonzero(seg["mask"]) > 500

    overlay = create_overlay_image(loaded, seg["mask"], seg["contour"])
    assert overlay.shape == loaded.shape


def test_manual_ellipse_and_calibrated_measurement():
    synth = generate_synthetic_wound_image(width=400, height=300, rx=50, ry=40, seed=22)
    seg = segment_wound_manual_ellipse(synth, 50, 50, 25, 25, 0)
    assert seg["confident"] is True
    assert seg["contour"] is not None

    # 40 px = 1.0 cm
    meas = measure_wound(seg["mask"], seg["contour"], reference_cm=1.0, reference_px=40.0)
    assert meas["calibrated"] is True
    assert meas["area_px"] > 0
    assert meas["area_cm2"] is not None and meas["area_cm2"] > 0
    assert meas["perimeter_px"] > 0
    assert meas["width_px"] > 0
    assert meas["height_px"] > 0


def test_percentage_reduction_and_estimator():
    assert calculate_percentage_reduction(100.0, 60.0) == 40.0
    assert calculate_percentage_reduction(100.0, 120.0) == -20.0

    # Reliable decreasing trend (4 points)
    est = estimate_healing_timeline(
        dates=["2026-11-01", "2026-11-05", "2026-11-09", "2026-11-13"],
        areas=[10.0, 8.0, 6.0, 4.0],
        target_area=0.0,
    )
    assert est["reliable"] is True
    assert est["days_remaining"] == 8
    assert est["avg_daily_change"] == -0.5

    # Increasing trend should NOT invent a healing date
    est_bad = estimate_healing_timeline(
        dates=["2026-11-01", "2026-11-05", "2026-11-09"],
        areas=[4.0, 5.0, 6.5],
        target_area=0.0,
    )
    assert est_bad["reliable"] is False
    assert est_bad["estimated_target_date"] is None


def test_database_persistence_and_pdf_report(tmp_path: Path):
    db_path = tmp_path / "test_woundai.db"
    img_dir = tmp_path / "images"
    init_db(db_path=db_path, images_dir=img_dir)

    inserted = load_synthetic_demo_data(db_path=db_path, images_dir=img_dir, only_if_empty=True)
    assert inserted == 7

    all_obs = get_all_observations(db_path=db_path)
    assert len(all_obs) == 7

    p1_obs = get_wound_observations("DEMO-P01", "WND-01", db_path=db_path)
    assert len(p1_obs) == 4

    dates = [o["observation_date"] for o in p1_obs]
    areas = [o["area_cm2"] for o in p1_obs]
    fig = build_healing_progress_figure(dates, areas, unit_label="cm²")
    assert len(fig.data) == 1

    pil_chart = render_chart_image_pil(dates, areas, unit_label="cm²")
    assert pil_chart.size == (800, 380)

    est = estimate_healing_timeline(dates, areas, target_area=0.0)
    pdf_bytes = generate_wound_pdf_report("DEMO-P01", "WND-01", p1_obs, estimator_result=est)
    assert pdf_bytes.startswith(b"%PDF")

    # Test delete
    assert delete_observation(p1_obs[0]["id"], db_path=db_path) is True
    assert len(get_wound_observations("DEMO-P01", "WND-01", db_path=db_path)) == 3
