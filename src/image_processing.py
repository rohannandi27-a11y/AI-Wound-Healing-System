"""
Image Processing Module for WoundAI.

IMPORTANT:
All functions in this module use classical computer vision / image processing
(OpenCV illumination normalization, skin-interior isolation, multi-scale local
LAB/HSV anomaly scoring, contour ranking, and GrabCut boundary refinement).
They do NOT claim to be a clinically validated deep learning / AI model.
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


def _normalize_lighting(rgb_image: np.ndarray) -> np.ndarray:
    """
    Reduce global color cast (warm/cool lighting) and normalize local brightness
    using subtle gray-world balancing + CLAHE on the LAB L-channel.
    """
    img_f = rgb_image.astype(np.float32)
    channel_means = np.mean(img_f, axis=(0, 1))
    gray_mean = float(np.mean(channel_means))
    scale = np.clip(gray_mean / np.maximum(channel_means, 1.0), 0.75, 1.35)
    balanced = np.clip(img_f * scale, 0, 255).astype(np.uint8)
    blended = cv2.addWeighted(rgb_image, 0.5, balanced, 0.5, 0)

    lab = cv2.cvtColor(blended, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_ch)
    lab_norm = cv2.merge([l_norm, a_ch, b_ch])
    return cv2.cvtColor(lab_norm, cv2.COLOR_LAB2RGB)


def _estimate_skin_interior_mask(norm_rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    Estimate the interior of the skin/body-part region so that:
    1. Non-skin backgrounds (table, wall, clothes) are excluded.
    2. The skin-to-background boundary rim is eroded away, preventing an entire
       finger/hand/limb from being mistaken for a wound.

    Returns None if the image is already mostly skin (>85%) or no clear skin region
    can be separated.
    """
    height, width = norm_rgb.shape[:2]
    total_pixels = float(height * width)

    ycrcb = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    lab = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2LAB)
    _, a_ch, _ = cv2.split(lab)

    # Broad skin + wound mask across light, medium, and dark skin tones
    skin_like = (
        ((cr >= 132) & (cr <= 185) & (cb >= 72) & (cb <= 140))
        | (a_ch >= 134)
    )
    skin_u8 = np.where(skin_like, 255, 0).astype(np.uint8)

    k = max(5, (min(height, width) // 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_OPEN, kernel, iterations=1)

    skin_ratio = float(np.count_nonzero(skin_u8)) / total_pixels
    if skin_ratio < 0.05 or skin_ratio > 0.85:
        return None

    # Dilate the non-skin background inward to strip away the finger/limb rim
    non_skin = cv2.bitwise_not(skin_u8)
    k_rim = max(9, (min(height, width) // 28) | 1)
    rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_rim, k_rim))
    non_skin_dilated = cv2.dilate(non_skin, rim_kernel, iterations=1)
    interior = cv2.bitwise_and(skin_u8, cv2.bitwise_not(non_skin_dilated))

    if np.count_nonzero(interior) < total_pixels * 0.02:
        return skin_u8
    return interior


def _compute_local_wound_anomaly(norm_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute a pixel-wise wound anomaly score relative to local surrounding tissue.

    Combines a medium-scale local contrast (captures small/thin cuts on fingers)
    and a larger-scale local contrast (captures wider wounds/ulcers), while gating
    out achromatic rulers, text, and neutral shadows.
    """
    height, width = norm_rgb.shape[:2]
    blurred = cv2.GaussianBlur(norm_rgb, (3, 3), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = [ch.astype(np.float32) for ch in cv2.split(lab)]

    # Medium kernel (~12% of min dim) catches small cuts on fingers without blurring in background
    k_med = max(17, (int(min(height, width) * 0.12) | 1))
    # Large kernel (~38% of min dim) catches wider wounds
    k_large = max(45, (int(min(height, width) * 0.38) | 1))

    med_a = cv2.GaussianBlur(a_ch, (k_med, k_med), 0)
    med_l = cv2.GaussianBlur(l_ch, (k_med, k_med), 0)
    large_a = cv2.GaussianBlur(a_ch, (k_large, k_large), 0)
    large_l = cv2.GaussianBlur(l_ch, (k_large, k_large), 0)
    large_b = cv2.GaussianBlur(b_ch, (k_large, k_large), 0)

    # Local redness excess (use max of medium and large scale so both small cuts & big wounds score)
    red_med = np.maximum(0.0, a_ch - med_a)
    red_large = np.maximum(0.0, a_ch - large_a)
    red_excess = np.maximum(red_med * 1.35, red_large)

    # Local chroma shift, gated toward genuinely reddish tissue (a_ch > 136)
    chroma_diff = np.sqrt((a_ch - large_a) ** 2 + (b_ch - large_b) ** 2)
    warm_gate = np.clip((a_ch - 134.0) / 10.0, 0.0, 1.0)

    # Local darkness cue ONLY for genuinely reddish/maroon scabs (a_ch >= 144),
    # so dark shadow creases between fingers/knuckles are ignored
    scab_gate = np.clip((a_ch - 142.0) / 8.0, 0.0, 1.0)
    dark_med = np.maximum(0.0, med_l - l_ch)
    dark_large = np.maximum(0.0, large_l - l_ch)
    dark_excess = np.maximum(dark_med * 1.1, dark_large * 0.45) * scab_gate

    # Saturation gate with 0.0 floor so achromatic (black/white/grey) objects score 0
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1].astype(np.float32)
    sat_weight = np.clip((s_ch - 22.0) / 40.0, 0.0, 1.0)

    # Gate by redness above image median so normal skin tones are suppressed
    med_global_a = float(np.median(a_ch))
    abs_red_gate = np.clip((a_ch - (med_global_a + 3.0)) / 10.0, 0.0, 1.0)

    anomaly = (
        (red_excess * 1.50 + chroma_diff * 0.45 * warm_gate + dark_excess)
        * sat_weight
        * np.maximum(abs_red_gate, scab_gate)
    )
    return anomaly.astype(np.float32), lab


def _refine_with_grabcut(
    norm_rgb: np.ndarray,
    coarse_mask: np.ndarray,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """
    Refine a coarse wound mask using OpenCV GrabCut on a downscaled working copy
    so the boundary hugs the wound edge and excludes healthy surrounding skin.
    """
    height, width = norm_rgb.shape[:2]
    max_dim = 320
    scale = min(1.0, max_dim / float(max(height, width)))
    if scale < 1.0:
        small_w = max(20, int(width * scale))
        small_h = max(20, int(height * scale))
        work_img = cv2.resize(norm_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
        work_mask = cv2.resize(coarse_mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    else:
        work_img = norm_rgb
        work_mask = coarse_mask.copy()

    gc_mask = np.full(work_mask.shape, cv2.GC_BGD, dtype=np.uint8)

    k_ring = max(7, (min(work_mask.shape) // 18) | 1)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ring, k_ring))
    prob_bg_zone = cv2.dilate(work_mask, ring_kernel, iterations=2) > 0
    gc_mask[prob_bg_zone] = cv2.GC_PR_BGD

    fg_zone = work_mask > 0
    gc_mask[fg_zone] = cv2.GC_PR_FGD

    k_core = max(3, (min(work_mask.shape) // 35) | 1)
    core_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_core, k_core))
    definite_fg = cv2.erode(work_mask, core_kernel, iterations=1) > 0
    if np.count_nonzero(definite_fg) >= 10:
        gc_mask[definite_fg] = cv2.GC_FGD

    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if not (has_fg and has_bg):
        return coarse_mask

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(work_img, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return coarse_mask

    refined_small = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    num_labels, labels = cv2.connectedComponents(refined_small)
    overlap_labels = set(np.unique(labels[work_mask > 0])) - {0}
    if not overlap_labels:
        return coarse_mask

    filtered_small = np.where(np.isin(labels, list(overlap_labels)), 255, 0).astype(np.uint8)

    if scale < 1.0:
        refined = cv2.resize(filtered_small, (width, height), interpolation=cv2.INTER_NEAREST)
    else:
        refined = filtered_small

    if roi_box is not None:
        x1, y1, x2, y2 = roi_box
        roi_mask = np.zeros_like(refined)
        roi_mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = 255
        refined = cv2.bitwise_and(refined, roi_mask)

    k_smooth = max(3, (min(height, width) // 120) | 1)
    smooth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_smooth, k_smooth))
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, smooth_kernel, iterations=1)
    return refined


def segment_wound_auto(
    rgb_image: np.ndarray,
    sensitivity: int = 50,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, object]:
    """
    Automatic wound boundary detection using OpenCV image processing.

    Designed to isolate both small cuts (e.g. on fingers/hands) and larger
    wounds (arms/legs/feet/knees) without selecting the surrounding healthy skin.
    """
    height, width = rgb_image.shape[:2]
    total_pixels = float(height * width)

    norm_rgb = _normalize_lighting(rgb_image)
    anomaly, lab_norm = _compute_local_wound_anomaly(norm_rgb)

    # Restrict search to skin interior when a clear limb/finger + background exists
    skin_interior = None if roi_box is not None else _estimate_skin_interior_mask(norm_rgb)
    if skin_interior is not None:
        anomaly_search = np.where(skin_interior > 0, anomaly, 0.0).astype(np.float32)
    else:
        anomaly_search = anomaly

    sens_clamped = max(10, min(90, int(sensitivity)))
    sens_norm = (sens_clamped - 10) / 80.0  # 0.0 .. 1.0

    max_anom = float(np.max(anomaly_search))
    fg_anom = anomaly_search[anomaly_search > 8.0]
    if max_anom > 14.0 and fg_anom.size > 30:
        fg_u8 = np.clip((fg_anom / max_anom) * 255.0, 0, 255).astype(np.uint8)
        otsu_u8, _ = cv2.threshold(fg_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_val = (float(otsu_u8) / 255.0) * max_anom
        base_thresh = max(14.0, otsu_val * (1.25 - 0.55 * sens_norm))
    else:
        base_thresh = 16.0

    binary = np.where(anomaly_search >= base_thresh, 255, 0).astype(np.uint8)

    if roi_box is not None:
        x1, y1, x2, y2 = roi_box
        roi_mask = np.zeros_like(binary)
        roi_mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = 255
        binary = cv2.bitwise_and(binary, roi_mask)

    # Open first to break thin shadow bridges (e.g. finger-to-wound), then close gaps inside scrapes
    kernel_size = max(3, (min(height, width) // 110) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    close_size = max(5, (min(height, width) // 55) | 1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Allow small cuts (down to 0.03% of image or 40 px) while rejecting huge skin regions
    min_area = max(40.0, total_pixels * 0.0003)
    if skin_interior is not None:
        skin_area = float(np.count_nonzero(skin_interior))
        max_area = min(total_pixels * 0.35, skin_area * 0.55)
    else:
        max_area = total_pixels * (0.70 if roi_box is not None else 0.35)

    valid_contours = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]

    # If only an oversized skin/limb region (>max_area) was found, re-threshold inside it
    if not valid_contours and contours:
        oversized = [c for c in contours if cv2.contourArea(c) > max_area]
        if oversized:
            skin_c = max(oversized, key=cv2.contourArea)
            skin_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(skin_mask, [skin_c], -1, 255, thickness=cv2.FILLED)
            k_erode = max(21, (min(height, width) // 12) | 1)
            erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode))
            eroded = cv2.erode(skin_mask, erode_kernel, iterations=1)
            if np.count_nonzero(eroded) < min_area:
                eroded = skin_mask
            inner_vals = anomaly_search[eroded > 0]
            if inner_vals.size > 30 and float(np.max(inner_vals)) > 12.0:
                inner_max = float(np.max(inner_vals))
                inner_u8 = np.clip((inner_vals / inner_max) * 255.0, 0, 255).astype(np.uint8)
                inner_otsu_u8, _ = cv2.threshold(
                    inner_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                inner_thresh = max((float(inner_otsu_u8) / 255.0) * inner_max, 0.45 * inner_max)
                inner_bin = np.where((anomaly_search >= inner_thresh) & (eroded > 0), 255, 0).astype(
                    np.uint8
                )
                inner_clean = cv2.morphologyEx(inner_bin, cv2.MORPH_CLOSE, kernel, iterations=2)
                inner_clean = cv2.morphologyEx(inner_clean, cv2.MORPH_OPEN, kernel, iterations=1)
                inner_contours, _ = cv2.findContours(
                    inner_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                valid_contours = [
                    c for c in inner_contours if min_area <= cv2.contourArea(c) <= max_area
                ]

    if not valid_contours:
        empty_mask = np.zeros((height, width), dtype=np.uint8)
        return {
            "mask": empty_mask,
            "contour": None,
            "wound_found": False,
            "confident": False,
            "confidence_score": 0.0,
            "error": (
                "No visible wound could be detected on skin. Please ensure the wound is clearly "
                "visible on a body part, adjust Sensitivity, or use Manual Boundary Correction."
            ),
            "warning": (
                "Automatic segmentation could not reliably detect a wound region. "
                "Try adjusting the sensitivity slider, setting a Region of Interest, "
                "or switching to Manual Boundary Correction."
            ),
            "method": "OpenCV Local-Contrast & GrabCut Segmentation",
        }

    # Rank candidate contours by wound-likeness:
    # combines anomaly intensity, actual redness above neutral, compactness, and area
    a_norm_ch = lab_norm[:, :, 1].astype(np.float32)
    best_contour = None
    best_score = -1.0
    for c in valid_contours:
        area = cv2.contourArea(c)
        perim = max(1.0, cv2.arcLength(c, True))
        compactness = min(1.0, (4.0 * np.pi * area) / (perim ** 2))
        touched = _count_touched_edges(c, width, height)
        border_penalty = 0.25 if touched >= 2 else (0.7 if touched == 1 else 1.0)

        c_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(c_mask, [c], -1, 255, thickness=cv2.FILLED)
        mean_anom = float(np.mean(anomaly_search[c_mask > 0]))
        mean_redness = max(1.0, float(np.mean(a_norm_ch[c_mask > 0])) - 128.0)

        score = (
            (mean_anom ** 1.0)
            * (mean_redness ** 2.2)
            * np.sqrt(area)
            * (0.25 + 0.75 * compactness)
            * border_penalty
        )
        if score > best_score:
            best_score = score
            best_contour = c

    coarse_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(coarse_mask, [best_contour], -1, 255, thickness=cv2.FILLED)

    # Expand from the high-confidence wound core to include the full surrounding
    # lighter-red and pinkish wound bed (not just the darkest central portion),
    # while stopping at healthy surrounding skin.
    bx, by, bw, bh = cv2.boundingRect(best_contour)
    expand_radius = min(
        int(min(height, width) * 0.25),
        max(28, int(max(bw, bh) * 1.10), int(min(height, width) * 0.12)),
    )
    k_exp = (expand_radius * 2) | 1
    exp_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_exp, k_exp))
    local_zone = cv2.dilate(coarse_mask, exp_kernel, iterations=1) > 0

    # Measure healthy skin baseline (LAB + HSV) just outside the local zone
    outer_ring = (
        cv2.dilate(
            coarse_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_exp + 36, k_exp + 36)),
            iterations=1,
        )
        > 0
    ) & (~local_zone)

    hsv_norm = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2HSV)
    h_norm_ch = hsv_norm[:, :, 0]
    s_norm_ch = hsv_norm[:, :, 1].astype(np.float32)
    l_norm_ch = lab_norm[:, :, 0].astype(np.float32)
    b_norm_ch = lab_norm[:, :, 2].astype(np.float32)

    if np.any(outer_ring):
        ring_a_vals = a_norm_ch[outer_ring]
        ring_s_vals = s_norm_ch[outer_ring]
        skin_mask_ring = (ring_a_vals >= 132.0) & (ring_s_vals >= 22.0)
        if np.any(skin_mask_ring):
            skin_a_base = float(np.median(ring_a_vals[skin_mask_ring]))
            skin_l_base = float(np.median(l_norm_ch[outer_ring][skin_mask_ring]))
            skin_b_base = float(np.median(b_norm_ch[outer_ring][skin_mask_ring]))
            skin_s_base = float(np.median(ring_s_vals[skin_mask_ring]))
        else:
            skin_a_base = float(np.median(ring_a_vals))
            skin_l_base = float(np.median(l_norm_ch[outer_ring]))
            skin_b_base = float(np.median(b_norm_ch[outer_ring]))
            skin_s_base = float(np.median(ring_s_vals))
    else:
        skin_a_base = float(np.median(a_norm_ch))
        skin_l_base = float(np.median(l_norm_ch))
        skin_b_base = float(np.median(b_norm_ch))
        skin_s_base = float(np.median(s_norm_ch))

    # Multi-cue inclusion for lighter red and pinkish wound regions:
    # 1. LAB redness excess above healthy skin (adaptive to sensitivity)
    a_excess_thresh = max(4.5, 9.5 - 4.5 * sens_norm)
    is_redder = a_norm_ch >= (skin_a_base + a_excess_thresh)

    # 2. Pinkish/light-red tissue: red/pink HSV hue + elevated saturation + mild LAB shift
    is_red_hue = (h_norm_ch <= 18) | (h_norm_ch >= 160)
    is_pinkish = (
        is_red_hue
        & (s_norm_ch >= max(28.0, skin_s_base + 8.0))
        & (a_norm_ch >= (skin_a_base + max(3.0, a_excess_thresh * 0.65)))
    )

    # 3. LAB color distance from surrounding healthy skin paired with mild redness
    delta_e_skin = np.sqrt(
        (l_norm_ch - skin_l_base) ** 2
        + (a_norm_ch - skin_a_base) ** 2
        + (b_norm_ch - skin_b_base) ** 2
    )
    is_distinct_wound_tone = (delta_e_skin >= max(10.0, 16.0 - 6.0 * sens_norm)) & (
        a_norm_ch >= (skin_a_base + 3.0)
    )

    nearby_wound = np.where(
        local_zone
        & (is_redder | is_pinkish | is_distinct_wound_tone | (anomaly_search >= base_thresh * 0.60)),
        255,
        0,
    ).astype(np.uint8)
    nearby_wound = cv2.bitwise_or(nearby_wound, coarse_mask)
    k_bridge = max(7, (min(height, width) // 42) | 1)
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bridge, k_bridge))
    nearby_wound = cv2.morphologyEx(nearby_wound, cv2.MORPH_CLOSE, bridge_kernel, iterations=2)

    # Keep component(s) connected to or immediately adjacent to the winning wound core
    num_lbl, lbl_map = cv2.connectedComponents(nearby_wound)
    seed_labels = set(np.unique(lbl_map[coarse_mask > 0])) - {0}
    if seed_labels:
        expanded_mask = np.where(np.isin(lbl_map, list(seed_labels)), 255, 0).astype(np.uint8)
        exp_contours, _ = cv2.findContours(expanded_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if exp_contours:
            exp_cand = max(exp_contours, key=cv2.contourArea)
            if cv2.contourArea(exp_cand) <= max_area:
                coarse_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.drawContours(coarse_mask, [exp_cand], -1, 255, thickness=cv2.FILLED)
                best_contour = exp_cand

    refined_mask = _refine_with_grabcut(norm_rgb, coarse_mask, roi_box=roi_box)
    refined_contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if refined_contours:
        cand = max(refined_contours, key=cv2.contourArea)
        # Guard against GrabCut leaking into the surrounding finger/skin
        if cv2.contourArea(cand) <= max_area and cv2.contourArea(cand) <= cv2.contourArea(best_contour) * 2.5:
            final_contour = cand
            final_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(final_mask, [final_contour], -1, 255, thickness=cv2.FILLED)
        else:
            final_contour = best_contour
            final_mask = coarse_mask
    else:
        final_contour = best_contour
        final_mask = coarse_mask

    # Post-segmentation healthy-skin exclusion: remove any edge/gap pixels inside
    # the mask that are indistinguishable from surrounding healthy skin so area
    # calculation counts ONLY the wound region.
    healthy_skin_like = (a_norm_ch < (skin_a_base + 3.0)) & (delta_e_skin < 9.0)
    trimmed_mask = np.where((final_mask > 0) & (~healthy_skin_like), 255, 0).astype(np.uint8)
    k_trim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    trimmed_mask = cv2.morphologyEx(trimmed_mask, cv2.MORPH_OPEN, k_trim, iterations=1)
    if np.count_nonzero(trimmed_mask) >= min_area:
        trim_contours, _ = cv2.findContours(
            trimmed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if trim_contours:
            final_contour = max(trim_contours, key=cv2.contourArea)
            final_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(final_mask, [final_contour], -1, 255, thickness=cv2.FILLED)

    final_area = float(np.count_nonzero(final_mask))
    area_ratio = final_area / total_pixels

    # Measure LAB contrast (Delta-E) between wound and immediate surrounding skin ring
    k_ring = max(9, (min(height, width) // 25) | 1)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ring, k_ring))
    ring_mask = cv2.dilate(final_mask, ring_kernel, iterations=2)
    ring_only = (ring_mask > 0) & (final_mask == 0)

    lab_f = lab_norm.astype(np.float32)
    if np.any(final_mask > 0) and np.any(ring_only):
        fg_lab = np.mean(lab_f[final_mask > 0], axis=0)
        bg_lab = np.mean(lab_f[ring_only], axis=0)
        delta_e = float(np.linalg.norm(fg_lab - bg_lab))
        a_contrast_fg_bg = float(fg_lab[1] - bg_lab[1])
    else:
        delta_e = 0.0
        a_contrast_fg_bg = 0.0

    # Verify the detected region is actually surrounded by human skin (not a red object on a desk/wall)
    ycrcb_norm = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2YCrCb)
    _, cr_ch, cb_ch = cv2.split(ycrcb_norm)
    skin_pixel_map = (
        (cr_ch >= 130)
        & (cr_ch <= 185)
        & (cb_ch >= 72)
        & (cb_ch <= 142)
        & (lab_norm[:, :, 1] >= 129)
        & (lab_norm[:, :, 0] >= 35)
    )
    ring_skin_fraction = float(np.mean(skin_pixel_map[ring_only])) if np.any(ring_only) else 0.0

    if ring_skin_fraction < 0.25:
        empty_mask = np.zeros((height, width), dtype=np.uint8)
        return {
            "mask": empty_mask,
            "contour": None,
            "wound_found": False,
            "confident": False,
            "confidence_score": 0.0,
            "error": (
                "No skin/body region with a visible wound was detected. "
                "Ensure the photograph shows a wound on skin (not a non-skin object or background)."
            ),
            "warning": None,
            "method": "OpenCV Local-Contrast & GrabCut Segmentation",
        }

    if delta_e < 10.0 or a_contrast_fg_bg < 4.0:
        empty_mask = np.zeros((height, width), dtype=np.uint8)
        return {
            "mask": empty_mask,
            "contour": None,
            "wound_found": False,
            "confident": False,
            "confidence_score": 0.0,
            "error": (
                "No visible wound was detected on the skin (insufficient contrast vs. healthy skin). "
                "If a faint wound is present, adjust Sensitivity or use Manual Boundary Correction."
            ),
            "warning": None,
            "method": "OpenCV Local-Contrast & GrabCut Segmentation",
        }

    warnings = []
    confidence_score = min(1.0, delta_e / 26.0)

    if area_ratio < 0.0005:
        warnings.append("Detected region is very small (<0.05% of image).")
        confidence_score *= 0.7
    elif area_ratio > 0.35 and roi_box is None:
        warnings.append("Detected region is unusually large (>35% of image).")
        confidence_score *= 0.5

    if _count_touched_edges(final_contour, width, height) >= 2:
        warnings.append("Detected region touches multiple image edges (possible background/lighting artifact).")
        confidence_score *= 0.5

    confident = len(warnings) == 0 and confidence_score >= 0.45
    warning_msg = None
    if not confident:
        if not warnings:
            warnings.append("Low segmentation confidence.")
        warning_msg = (
            "Automatic segmentation is uncertain: "
            + " ".join(warnings)
            + " Please verify or use Manual Boundary Correction before saving."
        )

    return {
        "mask": final_mask,
        "contour": final_contour,
        "wound_found": True,
        "confident": confident,
        "confidence_score": round(float(confidence_score), 2),
        "error": None,
        "warning": warning_msg,
        "method": "OpenCV Local-Contrast & GrabCut Segmentation",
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
    Useful when automatic segmentation is inaccurate due to lighting or skin tone.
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
        "wound_found": contour is not None,
        "confident": True,
        "confidence_score": 1.0,
        "error": None,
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

    if contour is not None:
        cv2.drawContours(output, [contour], -1, overlay_color, thickness=3)
    else:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(output, contours, -1, overlay_color, thickness=3)

    return output


def compute_wound_redness_score(
    rgb_image: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, object]:
    """
    Calculate an independent normalized wound redness score (0 to 100) using
    three separate LAB and HSV features strictly inside the segmented wound mask:

        Redness Score = 0.40 * Intensity + 0.30 * Coverage + 0.30 * Contrast

    Where:
      1. Intensity (0-100): Uses 75th and 90th percentile LAB 'a' and HSV
         saturation inside the mask so small intense red regions are not diluted.
      2. Coverage (0-100): Percentage of pixels inside the segmented mask
         showing clear reddish/pinkish hue and saturation.
      3. Contrast (0-100): Difference between wound upper-quartile redness
         (LAB 'a' p75) and the surrounding unaffected skin ring median 'a'.

    IMPORTANT:
    - Does NOT modify the segmented wound mask or physical wound area.
    - Experimental image-based indicator only; NOT proof of inflammation or
      a medical diagnosis.
    """
    if mask is None or np.count_nonzero(mask) < 20:
        return {
            "redness_score": 0.0,
            "redness_label": "Insufficient Data",
            "intensity_score": 0.0,
            "coverage_pct": 0.0,
            "contrast_score": 0.0,
            "low_confidence": True,
            "quality_warning": "Wound region is empty or too small (<20 px) for reliable redness analysis.",
        }

    mask_bool = mask > 0

    # Gentle lighting normalization so comparable wounds under slightly different
    # white balance or brightness are scored consistently, while still checking raw exposure.
    raw_lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    raw_l_vals = raw_lab[:, :, 0][mask_bool]
    mean_raw_l = float(np.mean(raw_l_vals))
    overexposed_frac = float(np.mean(raw_l_vals > 238))
    underexposed_frac = float(np.mean(raw_l_vals < 32))

    norm_rgb = _normalize_lighting(rgb_image)
    lab = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2LAB)
    _, a_ch, _ = cv2.split(lab)

    hsv = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, _ = cv2.split(hsv)

    a_vals = a_ch[mask_bool].astype(np.float32)
    h_vals = h_ch[mask_bool]
    s_vals = s_ch[mask_bool].astype(np.float32)

    # Surrounding unaffected skin ring baseline
    height, width = rgb_image.shape[:2]
    k_ring = max(9, (min(height, width) // 25) | 1)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ring, k_ring))
    ring_mask = cv2.dilate(np.where(mask_bool, 255, 0).astype(np.uint8), ring_kernel, iterations=2)
    ring_only = (ring_mask > 0) & (~mask_bool)
    if np.any(ring_only):
        ring_a = float(np.median(a_ch[ring_only]))
    else:
        ring_a = 128.0

    # --- Feature 1: Redness Intensity (0-100, upper percentiles avoid dilution) ---
    a_p75 = float(np.percentile(a_vals, 75))
    a_p90 = float(np.percentile(a_vals, 90))
    a_peak_blend = 0.55 * a_p75 + 0.45 * a_p90
    a_intensity_norm = min(1.0, max(0.0, (a_peak_blend - 130.0) / 42.0))

    red_hue_mask = (h_vals <= 18) | (h_vals >= 160)
    if np.any(red_hue_mask):
        s_p75 = float(np.percentile(s_vals[red_hue_mask], 75))
    else:
        s_p75 = float(np.percentile(s_vals, 75)) * 0.35
    sat_intensity_norm = min(1.0, max(0.0, s_p75 / 175.0))
    intensity_score = (0.70 * a_intensity_norm + 0.30 * sat_intensity_norm) * 100.0

    # --- Feature 2: Redness Coverage % (0-100) ---
    # Pixels that have clear reddish/pinkish hue + saturation or strong LAB 'a'
    red_pixel_mask = (red_hue_mask & (s_vals >= 40.0) & (a_vals >= 136.0)) | (
        a_vals >= max(142.0, ring_a + 8.0)
    )
    coverage_pct = float(np.mean(red_pixel_mask)) * 100.0

    # --- Feature 3: Redness Contrast vs. Nearby Unaffected Skin (0-100) ---
    a_contrast = max(0.0, a_p75 - ring_a)
    contrast_score = min(1.0, a_contrast / 30.0) * 100.0

    raw_score = 0.40 * intensity_score + 0.30 * coverage_pct + 0.30 * contrast_score
    redness_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

    if redness_score >= 65.0:
        redness_label = "Elevated Redness"
    elif redness_score >= 30.0:
        redness_label = "Moderate Redness"
    else:
        redness_label = "Low Redness"

    quality_warning = None
    low_confidence = False
    if mean_raw_l > 232.0 or overexposed_frac > 0.35:
        low_confidence = True
        quality_warning = (
            "Low-confidence redness warning: wound region is overexposed (bright glare); "
            "reliable comparison is not possible."
        )
    elif mean_raw_l < 40.0 or underexposed_frac > 0.40:
        low_confidence = True
        quality_warning = (
            "Low-confidence redness warning: wound region is very dark/underexposed (heavy shadow); "
            "reliable comparison is not possible."
        )

    return {
        "redness_score": redness_score,
        "redness_label": redness_label,
        "intensity_score": round(intensity_score, 1),
        "coverage_pct": round(coverage_pct, 1),
        "contrast_score": round(contrast_score, 1),
        "low_confidence": low_confidence,
        "quality_warning": quality_warning,
    }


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
    cv2.line(annotated, (x1, y1), (x2, y2), (15, 23, 42), thickness=4)
    cv2.line(annotated, (x1, y1), (x2, y2), (56, 189, 248), thickness=2)
    cv2.circle(annotated, (x1, y1), 6, (13, 148, 136), -1)
    cv2.circle(annotated, (x2, y2), 6, (13, 148, 136), -1)

    pixel_length = float(np.hypot(x2 - x1, y2 - y1))
    return annotated, pixel_length
