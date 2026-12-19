"""Frequency-domain (2D FFT) and Error Level Analysis (ELA) forensic signals."""

import io
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from facetruth.core.models import FrequencyMetrics


def compute_fft_analysis(rgb_crop: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute 2D FFT magnitude spectrum and spectral anomaly score (0-100)."""
    resized = cv2.resize(rgb_crop, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Apply Hann window to eliminate boundary edge leakage in FFT
    win = np.outer(np.hanning(256), np.hanning(256)).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(gray * win))
    mag = np.log1p(np.abs(f))

    # Radial energy distribution
    cy, cx = 128, 128
    y_idx, x_idx = np.ogrid[:256, :256]
    r = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)

    low_band = mag[(r >= 4) & (r < 28)]
    mid_band = mag[(r >= 28) & (r < 75)]
    high_band = mag[(r >= 75) & (r < 120)]

    low_e = float(np.mean(low_band)) + 1e-6
    mid_e = float(np.mean(mid_band))
    high_e = float(np.mean(high_band))

    # Diffusion/GAN portraits exhibit either excess synthetic HF micro-ringing or unnatural HF cutoff
    hf_ratio = high_e / low_e
    mid_ratio = mid_e / low_e

    # Check periodic checkerboard/grid peaks in high frequencies
    hf_mask = (r >= 45) & (r < 120)
    hf_vals = mag[hf_mask]
    peak_ratio = float((np.percentile(hf_vals, 99.5) - np.median(hf_vals)) / (np.std(hf_vals) + 1e-6))

    # Real camera face crops typically sit around hf_ratio ~0.52-0.61 and mid_ratio ~0.68-0.75
    excess_hf = np.clip((hf_ratio - 0.615) / 0.085, 0.0, 1.0) * 48.0
    excess_mid = np.clip((mid_ratio - 0.755) / 0.075, 0.0, 1.0) * 28.0
    cutoff_hf = np.clip((0.46 - hf_ratio) / 0.16, 0.0, 1.0) * 45.0
    spike_anomaly = np.clip((peak_ratio - 2.35) / 1.8, 0.0, 1.0) * 32.0
    spectral_score = float(np.clip(max(excess_hf + excess_mid, cutoff_hf) + spike_anomaly, 0.0, 100.0))

    # Build RGB visual heatmap of the FFT spectrum
    norm_mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    fft_bgr = cv2.applyColorMap(norm_mag, cv2.COLORMAP_INFERNO)
    fft_rgb = cv2.cvtColor(fft_bgr, cv2.COLOR_BGR2RGB)
    return round(spectral_score, 1), fft_rgb


def compute_ela_analysis(rgb_image: np.ndarray, quality: int = 90) -> tuple[float, np.ndarray]:
    """Compute Error Level Analysis (ELA) map by recompressing at fixed JPEG quality."""
    pil_img = Image.fromarray(rgb_image)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)

    diff = np.abs(rgb_image.astype(np.float32) - recompressed)
    # Amplify residuals for visibility
    ela_vis = np.clip(diff * 12.0, 0, 255).astype(np.uint8)

    # Compare regional ELA variance (spliced/deepfake faces often show mismatched compression residual)
    gray_diff = np.mean(diff, axis=2)
    local_mean = uniform_filter(gray_diff, size=24)
    regional_std = float(np.std(local_mean))
    ela_score = float(np.clip((regional_std / 3.8) * 100.0, 0.0, 100.0))
    return round(ela_score, 1), ela_vis


def compute_noise_consistency(rgb_crop: np.ndarray) -> float:
    """Estimate natural camera sensor noise consistency across facial patches (0-100)."""
    resized = cv2.resize(rgb_crop, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    denoised = cv2.GaussianBlur(resized, (5, 5), 1.0)
    residual = np.mean(np.abs(resized - denoised), axis=2)

    # Split into 4x4 grid and check variance of patch noise levels
    patches = []
    step = 56
    for y in range(0, 224, step):
        for x in range(0, 224, step):
            patches.append(float(np.std(residual[y : y + step, x : x + step])))

    mean_noise = float(np.mean(patches)) + 1e-6
    cv_noise = float(np.std(patches)) / mean_noise
    # Overly smooth synthetic skin yields very low mean_noise; inconsistent swaps yield high cv_noise
    smooth_penalty = np.clip((1.6 - mean_noise) / 1.4, 0.0, 1.0) * 45.0
    inconsistency_penalty = np.clip((cv_noise - 0.35) / 0.65, 0.0, 1.0) * 55.0
    consistency = float(np.clip(100.0 - (smooth_penalty + inconsistency_penalty), 0.0, 100.0))
    return round(consistency, 1)


def compute_texture_anomaly(rgb_crop: np.ndarray) -> float:
    """Detect synthetic airbrushed skin, chroma/luma noise decoupling, and hyper-sharp edge disparity."""
    native_min = min(rgb_crop.shape[:2])
    resized = cv2.resize(rgb_crop, (192, 192), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ycrcb = cv2.cvtColor(resized, cv2.COLOR_RGB2YCrCb).astype(np.float32)

    # 1. Eye/brow sharpness vs inner cheek smoothness ratio (only penalize extreme synthetic disparity)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    upper_band = float(np.mean(lap[42:82, 42:150]))
    cheek_band = float(np.mean(lap[95:135, 48:144])) + 1e-5
    edge_skin_ratio = upper_band / cheek_band
    disparity_score = float(np.clip((edge_skin_ratio - 2.15) / 0.75, 0.0, 1.0) * 55.0)

    # 2. Inner skin micro-texture deficit (only meaningful on high-res crops, not 480p webcams)
    hf_y = gray - cv2.GaussianBlur(gray, (5, 5), 1.0)
    skin_std = float(np.std(hf_y[64:144, 56:136]))
    res_weight = 1.0 if native_min >= 240 else 0.25
    porcelain_score = float(np.clip((3.2 - skin_std) / 2.2, 0.0, 1.0) * 30.0) * res_weight

    # 3. Unnatural chroma uniformity (real camera sensors have chroma grain; heavy airbrushing kills it)
    hf_cr = ycrcb[:, :, 1] - cv2.GaussianBlur(ycrcb[:, :, 1], (5, 5), 1.0)
    hf_cb = ycrcb[:, :, 2] - cv2.GaussianBlur(ycrcb[:, :, 2], (5, 5), 1.0)
    cl_ratio = (float(np.std(hf_cr)) + float(np.std(hf_cb))) / (float(np.std(hf_y)) + 1e-5)
    chroma_score = float(np.clip((0.14 - cl_ratio) / 0.10, 0.0, 1.0) * 25.0)

    return round(float(np.clip(disparity_score + porcelain_score + chroma_score, 0.0, 100.0)), 1)


def analyze_frequency(rgb_crop: np.ndarray) -> FrequencyMetrics:
    """Run full frequency, ELA, texture, and noise-residual forensics on a face crop."""
    spectral_score, fft_rgb = compute_fft_analysis(rgb_crop)
    ela_score, ela_rgb = compute_ela_analysis(rgb_crop)
    noise_consistency = compute_noise_consistency(rgb_crop)
    texture_anomaly = compute_texture_anomaly(rgb_crop)
    return FrequencyMetrics(
        spectral_anomaly_score=spectral_score,
        ela_score=ela_score,
        noise_consistency=noise_consistency,
        texture_anomaly_score=texture_anomaly,
        fft_preview=fft_rgb,
        ela_preview=ela_rgb,
    )
