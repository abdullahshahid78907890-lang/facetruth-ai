"""Image and face quality evaluation for forensic reliability gating."""

import cv2
import numpy as np

from facetruth.config import THRESHOLDS
from facetruth.core.models import QualityMetrics


def evaluate_face_quality(rgb_crop: np.ndarray, face_w: int, face_h: int) -> QualityMetrics:
    """Compute sharpness, exposure, and resolution quality scores (0-100)."""
    warnings = []
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)

    # 1. Sharpness via Laplacian variance (normalized to 0-100)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = float(np.clip((np.log1p(lap_var) / np.log1p(900.0)) * 100.0, 0.0, 100.0))
    if lap_var < 45.0:
        warnings.append("Blurry / low-detail face region")

    # 2. Exposure / dynamic range balance
    mean_lum = float(np.mean(gray))
    std_lum = float(np.std(gray))
    # Ideal mean luminance ~128, healthy contrast std ~45+
    lum_penalty = abs(mean_lum - 128.0) / 128.0
    contrast_factor = min(1.0, std_lum / 48.0)
    exposure_score = float(np.clip((1.0 - 0.55 * lum_penalty) * (0.4 + 0.6 * contrast_factor) * 100.0, 0.0, 100.0))
    if mean_lum < 45.0:
        warnings.append("Underexposed / dark face")
    elif mean_lum > 220.0:
        warnings.append("Overexposed / blown highlights")

    # 3. Resolution gate
    min_dim = min(face_w, face_h)
    resolution_ok = min_dim >= THRESHOLDS.min_face_px
    res_score = float(np.clip((min_dim / 160.0) * 100.0, 15.0, 100.0))
    if not resolution_ok:
        warnings.append(f"Low face resolution ({face_w}x{face_h}px)")

    overall = float(np.clip(0.45 * sharpness_score + 0.30 * exposure_score + 0.25 * res_score, 0.0, 100.0))

    return QualityMetrics(
        overall_score=round(overall, 1),
        sharpness_score=round(sharpness_score, 1),
        exposure_score=round(exposure_score, 1),
        resolution_ok=resolution_ok,
        face_width=face_w,
        face_height=face_h,
        warnings=warnings,
    )
