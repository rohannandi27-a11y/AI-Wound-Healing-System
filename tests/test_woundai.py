"""Unit tests for WoundAI core modules."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from src.charts import (
    build_healing_progress_figure,
    build_redness_trend_figure,
    render_chart_image_pil,
)
from src.database import (
    delete_observation,
    get_all_observations,
    get_wound_observations,
    init_db,
    save_observation,
)
from src.estimator import estimate_healing_timeline
from src.image_processing import (
    compute_wound_redness_score,
    create_overlay_image,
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


def test_segmentation_avoids_surrounding_skin_across_limb_backgrounds():
    """
    Simulate wounds on different body locations (limb + non-skin background)
    and verify the mask isolates the wound rather than selecting the whole skin region.
    """
    for seed, rx, ry in [(10, 55, 40), (20, 45, 30), (30, 65, 45)]:
        img = generate_synthetic_wound_image(
            width=480,
            height=360,
            rx=rx,
            ry=ry,
            seed=seed,
            include_limb_background=True,
        )
        seg = segment_wound_auto(img, sensitivity=52)
        assert seg["contour"] is not None
        mask_area = np.count_nonzero(seg["mask"])
        expected_wound_area = np.pi * rx * ry
        # Mask must stay close to the wound, NOT expand to the whole limb (~60,000+ px)
        assert expected_wound_area * 0.4 < mask_area < expected_wound_area * 2.2


def test_small_cut_on_finger_does_not_select_finger():
    """
    Simulate a narrow finger against a neutral desk background with a small/minor cut.
    Verify that segmentation isolates the small cut rather than the entire finger.
    """
    import cv2

    width, height = 480, 360
    img = np.full((height, width, 3), (232, 236, 240), dtype=np.uint8)
    # Draw a narrow finger (~18% of image)
    cv2.ellipse(img, (240, 210), (52, 145), 5, 0, 360, (224, 184, 160), -1)
    # Draw a small thin cut on the finger (~250-400 px)
    cv2.ellipse(img, (242, 175), (16, 4), -12, 0, 360, (155, 42, 48), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    seg = segment_wound_auto(img, sensitivity=50)
    assert seg["contour"] is not None
    mask_area = np.count_nonzero(seg["mask"])
    # Finger area is ~23,600 px; cut is ~200-450 px. Must NOT select the finger.
    assert 80 <= mask_area <= 1200


def test_segmentation_handles_lighting_and_skin_tones():
    """Test segmentation under dim, bright, warm lighting and light/medium/dark skin tones."""
    skin_tones = [
        (235, 202, 178),  # Light
        (195, 148, 118),  # Medium
        (135, 92, 70),    # Darker
    ]
    for idx, skin in enumerate(skin_tones):
        base = generate_synthetic_wound_image(
            rx=60,
            ry=44,
            seed=50 + idx,
            skin_rgb=skin,
            include_limb_background=True,
        )
        # Dim lighting & warm cast variants
        dim = np.clip(base.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
        warm = np.clip(base.astype(np.float32) * np.array([1.1, 1.0, 0.85]), 0, 255).astype(np.uint8)

        for variant in (base, dim, warm):
            seg = segment_wound_auto(variant, sensitivity=55)
            assert seg["contour"] is not None
            area = np.count_nonzero(seg["mask"])
            assert 1500 < area < 25000


def test_segmentation_includes_lighter_pinkish_surrounding_region():
    """
    Verify that when a wound has a small dark-red center surrounded by a
    larger lighter red/pinkish wound region, segmentation captures the
    complete visible wound rather than only the dark-red center.
    """
    import cv2

    width, height = 480, 360
    img = np.full((height, width, 3), (225, 190, 165), dtype=np.uint8)
    # Outer lighter pinkish wound bed (~12,500 px)
    cv2.ellipse(img, (240, 180), (80, 50), 0, 0, 360, (212, 132, 126), -1)
    # Smaller dark-red center (~1,800 px)
    cv2.ellipse(img, (240, 180), (30, 19), 0, 0, 360, (145, 38, 42), -1)
    img = cv2.GaussianBlur(img, (5, 5), 0)

    seg = segment_wound_auto(img, sensitivity=50)
    assert seg["contour"] is not None
    mask_area = np.count_nonzero(seg["mask"])
    # Dark center alone is ~1,800 px; full pinkish+dark wound is ~12,500 px.
    # Must capture substantially more than just the dark-red center.
    assert mask_area > 7500
    assert mask_area < 20000


def test_non_skin_scene_rejected_with_error():
    """A red object on a non-skin background (e.g. desk/wall) must not be detected as a wound."""
    import cv2

    # Cool blue-grey desk with a bright red circle (no skin)
    non_skin = np.full((300, 400, 3), (110, 130, 155), dtype=np.uint8)
    cv2.circle(non_skin, (200, 150), 40, (190, 35, 35), -1)

    seg = segment_wound_auto(non_skin, sensitivity=52)
    assert seg["wound_found"] is False
    assert seg["contour"] is None
    assert seg["error"] is not None
    assert "skin" in seg["error"].lower()


def test_uncertain_measurement_labelled_on_blank_skin():
    """A uniform skin image with no wound should report wound_found=False and uncertain=True."""
    blank_skin = np.full((300, 400, 3), (220, 185, 162), dtype=np.uint8)
    seg = segment_wound_auto(blank_skin, sensitivity=50)
    meas = measure_wound(
        seg["mask"],
        seg["contour"],
        confident=bool(seg.get("confident", True)),
        uncertainty_note=seg.get("warning"),
    )
    assert seg["wound_found"] is False
    assert seg["confident"] is False
    assert meas["uncertain"] is True


def test_manual_ellipse_and_calibrated_measurement():
    synth = generate_synthetic_wound_image(width=400, height=300, rx=50, ry=40, seed=22)
    seg = segment_wound_manual_ellipse(synth, 50, 50, 25, 25, 0)
    assert seg["confident"] is True
    assert seg["contour"] is not None

    # 40 px = 1.0 cm
    meas = measure_wound(seg["mask"], seg["contour"], reference_cm=1.0, reference_px=40.0)
    assert meas["calibrated"] is True
    assert meas["uncertain"] is False
    assert meas["area_px"] > 0
    assert meas["area_cm2"] is not None and meas["area_cm2"] > 0
    assert meas["perimeter_px"] > 0
    assert meas["width_px"] > 0
    assert meas["height_px"] > 0


def test_controlled_followup_pair_approx_50_percent_reduction():
    """Verify initial vs follow-up comparison on controlled synthetic ~50% smaller wound."""
    init_img, follow_img = generate_controlled_followup_pair()
    seg_init = segment_wound_auto(init_img, sensitivity=52)
    seg_follow = segment_wound_auto(follow_img, sensitivity=52)

    m_init = measure_wound(seg_init["mask"], seg_init["contour"])
    m_follow = measure_wound(seg_follow["mask"], seg_follow["contour"])

    pct_red = calculate_percentage_reduction(m_init["area_px"], m_follow["area_px"])
    assert pct_red is not None
    assert 38.0 <= pct_red <= 62.0


def test_redness_consistency_area_independence_and_quality():
    """
    Test:
      1. Higher redness produces a higher score under comparable conditions.
      2. Larger area with lower redness scores LOWER than smaller area with higher redness.
      3. Poor lighting (overexposed/dark) triggers low-confidence quality warnings.
    """
    import cv2

    # Base skin image
    skin = (225, 190, 165)

    # Large area, low/pale redness
    img_large_pale = np.full((300, 400, 3), skin, dtype=np.uint8)
    mask_large = np.zeros((300, 400), dtype=np.uint8)
    cv2.ellipse(img_large_pale, (200, 150), (85, 60), 0, 0, 360, (218, 165, 152), -1)
    cv2.ellipse(mask_large, (200, 150), (85, 60), 0, 0, 360, 255, -1)

    # Small area, intense redness
    img_small_intense = np.full((300, 400, 3), skin, dtype=np.uint8)
    mask_small = np.zeros((300, 400), dtype=np.uint8)
    cv2.ellipse(img_small_intense, (200, 150), (32, 24), 0, 0, 360, (175, 40, 45), -1)
    cv2.ellipse(mask_small, (200, 150), (32, 24), 0, 0, 360, 255, -1)

    r_large_pale = compute_wound_redness_score(img_large_pale, mask_large)
    r_small_intense = compute_wound_redness_score(img_small_intense, mask_small)

    assert r_small_intense["redness_score"] > r_large_pale["redness_score"]
    assert r_small_intense["low_confidence"] is False

    # Poor lighting: very dark/underexposed
    img_dark = np.full((300, 400, 3), 18, dtype=np.uint8)
    r_dark = compute_wound_redness_score(img_dark, mask_small)
    assert r_dark["low_confidence"] is True
    assert r_dark["quality_warning"] is not None


def test_intelligent_monitoring_all_categories_and_care_guidance():
    """
    Test:
      - 1 observation -> INSUFFICIENT DATA
      - Area increasing while redness decreases -> MIXED TREND
      - Both area and redness increasing -> NEEDS ATTENTION
      - Both area and redness decreasing -> IMPROVING TREND
      - Stable measurements -> NO CLEAR CHANGE
      - Poor quality -> INSUFFICIENT DATA
      - Personalized care guidance safety restrictions
    """
    # 1. Only one observation
    res_one = analyze_observation_history(
        [{"area_px": 1000, "calibrated": False, "redness_score": 55.0}]
    )
    assert res_one["status"] == "INSUFFICIENT DATA"

    # 2. Area increasing (+12%) while redness decreases (-18%) -> MIXED TREND
    res_mixed = analyze_observation_history(
        [
            {"area_px": 1000, "calibrated": False, "redness_score": 60.0},
            {"area_px": 1120, "calibrated": False, "redness_score": 49.2},
        ]
    )
    assert res_mixed["status"] == "MIXED TREND"
    assert "12.0%" in res_mixed["summary"]
    assert "18.0%" in res_mixed["summary"]

    # 3. Both area and redness increasing -> NEEDS ATTENTION
    res_att = analyze_observation_history(
        [
            {"area_px": 1000, "calibrated": False, "redness_score": 40.0},
            {"area_px": 1200, "calibrated": False, "redness_score": 62.0},
        ]
    )
    assert res_att["status"] == "NEEDS ATTENTION"

    # 4. Both area and redness decreasing across multiple observations -> IMPROVING TREND
    res_imp = analyze_observation_history(
        [
            {"area_px": 1200, "calibrated": False, "redness_score": 68.0},
            {"area_px": 950, "calibrated": False, "redness_score": 55.0},
            {"area_px": 700, "calibrated": False, "redness_score": 42.0},
        ]
    )
    assert res_imp["status"] == "IMPROVING TREND"

    # 5. Stable measurements -> NO CLEAR CHANGE
    res_stable = analyze_observation_history(
        [
            {"area_px": 1000, "calibrated": False, "redness_score": 45.0},
            {"area_px": 1010, "calibrated": False, "redness_score": 46.0},
        ]
    )
    assert res_stable["status"] == "NO CLEAR CHANGE"

    # 6. Poor quality warning -> INSUFFICIENT DATA
    res_poor = analyze_observation_history(
        [
            {"area_px": 1000, "calibrated": False, "redness_score": 45.0},
            {
                "area_px": 800,
                "calibrated": False,
                "redness_score": 20.0,
                "quality_warning": "Underexposed",
            },
        ]
    )
    assert res_poor["status"] == "INSUFFICIENT DATA"

    # 7. Personalized care guidance safety restrictions
    import re

    for res in (res_one, res_mixed, res_att, res_imp, res_stable):
        g = generate_care_guidance(res)
        assert g["heading"] == "Recommended Care and Next Steps"
        full_text = (g["explanation"] + " " + " ".join(g["next_steps"])).lower()
        assert not re.search(r"\bmassage\b", full_text)
        assert not re.search(r"\bice\b", full_text)
        assert not re.search(r"\bantibiotic\b", full_text)


def test_redness_score_and_monitoring_status():
    """Verify independent redness scoring (0-100) and monitoring indicator."""
    synth = generate_synthetic_wound_image(rx=60, ry=44, seed=99)
    seg = segment_wound_auto(synth, sensitivity=52)
    mask_area_before = np.count_nonzero(seg["mask"])

    red_info = compute_wound_redness_score(synth, seg["mask"])
    assert 0.0 <= red_info["redness_score"] <= 100.0
    assert red_info["redness_score"] > 20.0
    # Redness analysis must never alter the segmented mask
    assert np.count_nonzero(seg["mask"]) == mask_area_before

    # Overexposed image should trigger a quality warning
    bright = np.full((200, 200, 3), 250, dtype=np.uint8)
    mask_box = np.zeros((200, 200), dtype=np.uint8)
    mask_box[60:140, 60:140] = 255
    bright_info = compute_wound_redness_score(bright, mask_box)
    assert bright_info["quality_warning"] is not None

    mon_att = compute_monitoring_status(area_pct_reduction=10.0, redness_score=72.0)
    assert mon_att["status"] == "Requires Attention"

    mon_imp = compute_monitoring_status(area_pct_reduction=25.0, redness_score=40.0, redness_change=-5.0)
    assert mon_imp["status"] == "Improving Trend"


def test_estimator_cases_a_b_c_and_non_decreasing():
    """Verify Case A (1 obs), Case B (2 obs), Case C (3+ obs), increasing, and unchanged."""
    # CASE A: 1 observation
    est_a = estimate_healing_timeline(dates=["2026-11-01"], areas=[10.0], redness_scores=[55.0])
    assert est_a["case"] == "CASE_A_SINGLE"
    assert est_a["reliable"] is False
    assert est_a["estimated_target_date"] is None
    assert "Insufficient data" in est_a["message"]

    # CASE B: 2 observations (decreasing -> low-confidence provisional estimate)
    est_b = estimate_healing_timeline(
        dates=["2026-11-01", "2026-11-05"],
        areas=[10.0, 6.0],
        redness_scores=[60.0, 50.0],
    )
    assert est_b["case"] == "CASE_B_TWO"
    assert est_b["reliable"] is True
    assert "LOW-CONFIDENCE" in est_b["confidence_label"]
    assert est_b["redness_change"] == -10.0
    assert est_b["days_remaining"] == 6

    # CASE C: 3+ observations (decreasing)
    est_c = estimate_healing_timeline(
        dates=["2026-11-01", "2026-11-05", "2026-11-09", "2026-11-13"],
        areas=[10.0, 8.0, 6.0, 4.0],
        target_area=0.0,
        redness_scores=[65.0, 55.0, 48.0, 40.0],
    )
    assert est_c["case"] == "CASE_C_MULTI"
    assert est_c["reliable"] is True
    assert est_c["days_remaining"] == 8
    assert est_c["redness_change"] == -25.0

    # Increasing area -> no healing date invented
    est_inc = estimate_healing_timeline(
        dates=["2026-11-01", "2026-11-05", "2026-11-09"],
        areas=[4.0, 5.0, 6.5],
    )
    assert est_inc["reliable"] is False
    assert est_inc["estimated_target_date"] is None

    # Unchanged area -> no healing date invented
    est_flat = estimate_healing_timeline(
        dates=["2026-11-01", "2026-11-05", "2026-11-09"],
        areas=[5.0, 5.0, 5.0],
    )
    assert est_flat["reliable"] is False
    assert est_flat["estimated_target_date"] is None


def test_database_migration_preserves_existing_records(tmp_path: Path):
    """Ensure init_db safely migrates an older database schema without losing records."""
    import sqlite3

    db_path = tmp_path / "legacy_woundai.db"
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Create legacy table without redness_score and monitoring_status
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                wound_id TEXT NOT NULL,
                observation_date TEXT NOT NULL,
                wound_category TEXT,
                area_px REAL NOT NULL,
                perimeter_px REAL NOT NULL,
                width_px REAL NOT NULL,
                height_px REAL NOT NULL,
                calibrated INTEGER NOT NULL DEFAULT 0,
                area_cm2 REAL,
                perimeter_cm REAL,
                width_cm REAL,
                height_cm REAL,
                segmentation_method TEXT,
                is_synthetic INTEGER NOT NULL DEFAULT 0,
                original_image_path TEXT NOT NULL,
                processed_image_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO observations (
                patient_id, wound_id, observation_date, wound_category,
                area_px, perimeter_px, width_px, height_px,
                original_image_path, processed_image_path, created_at
            ) VALUES ('OLD-P1', 'WND-1', '2026-10-01', 'Cut', 500, 90, 25, 20, 'a.png', 'b.png', '2026-10-01T10:00:00')
            """
        )
        conn.commit()

    # Run init_db (should migrate safely and keep the legacy row)
    init_db(db_path=db_path, images_dir=img_dir)
    rows = get_all_observations(db_path=db_path)
    assert len(rows) == 1
    assert rows[0]["patient_id"] == "OLD-P1"
    assert "redness_score" in rows[0]
    assert "monitoring_status" in rows[0]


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
    assert inserted == 9

    all_obs = get_all_observations(db_path=db_path)
    assert len(all_obs) == 9

    p1_obs = get_wound_observations("DEMO-P01", "WND-01", db_path=db_path)
    assert len(p1_obs) == 4

    dates = [o["observation_date"] for o in p1_obs]
    areas = [o["area_cm2"] for o in p1_obs]
    redness = [o["redness_score"] for o in p1_obs]
    fig = build_healing_progress_figure(dates, areas, unit_label="cm²")
    assert len(fig.data) == 1

    red_fig = build_redness_trend_figure(dates, redness)
    assert len(red_fig.data) == 1

    pil_chart = render_chart_image_pil(dates, areas, unit_label="cm²")
    assert pil_chart.size == (800, 380)

    est = estimate_healing_timeline(dates, areas, target_area=0.0, redness_scores=redness)
    pdf_bytes = generate_wound_pdf_report("DEMO-P01", "WND-01", p1_obs, estimator_result=est)
    assert pdf_bytes.startswith(b"%PDF")

    # Test delete
    assert delete_observation(p1_obs[0]["id"], db_path=db_path) is True
    assert len(get_wound_observations("DEMO-P01", "WND-01", db_path=db_path)) == 3
