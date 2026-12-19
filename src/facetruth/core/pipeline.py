"""End-to-end FaceTruth AI forensic pipeline orchestrating detection, ViT, FFT, ELA, and XAI."""

from pathlib import Path
import time
from typing import Dict, List, Optional
import cv2
import numpy as np

from facetruth.config import THRESHOLDS
from facetruth.core.classifier import FaceForensicClassifier
from facetruth.core.face_detector import FaceDetector
from facetruth.core.frequency import analyze_frequency
from facetruth.core.metadata import inspect_metadata
from facetruth.core.models import (
    FaceAnalysis,
    FaceBox,
    ImageAnalysisResult,
    MetadataReport,
)
from facetruth.core.quality import evaluate_face_quality


def _classify_verdict(ai_percent: float) -> tuple[str, str]:
    if ai_percent >= THRESHOLDS.ai_likely_min:
        return "Likely AI-Generated", "ai"
    if ai_percent <= THRESHOLDS.human_likely_max:
        return "Likely Real Human", "human"
    return "Inconclusive / Edited", "uncertain"


def _compute_generator_breakdown(
    artificial_p: float,
    deepfake_p: float,
    real_p: float,
    spectral_anomaly: float,
    ai_software: Optional[str],
) -> Dict[str, float]:
    """Estimate interpretable generator-family likelihood breakdown summing to ~100%."""
    # Split generative AI weight across major synthesis families using spectral/texture cues
    diff_share = artificial_p * (0.45 + 0.15 * (1.0 - spectral_anomaly / 100.0))
    mj_flux_share = artificial_p * 0.35
    gan_share = max(0.0, artificial_p - diff_share - mj_flux_share) + (
        artificial_p * 0.12 * (spectral_anomaly / 100.0)
    )

    scores = {
        "Human Made (Real)": real_p * 100.0,
        "Diffusion (SD / Flux / DALL-E)": (diff_share + mj_flux_share * 0.45) * 100.0,
        "Midjourney / Photoreal AI": (mj_flux_share * 0.55) * 100.0,
        "Deepfake / Face-Swap": deepfake_p * 100.0,
        "GAN (StyleGAN)": gan_share * 100.0,
    }

    if ai_software:
        sw = ai_software.lower()
        if "midjourney" in sw:
            scores["Midjourney / Photoreal AI"] += 15.0
        elif "diffusion" in sw or "flux" in sw or "dall" in sw or "firefly" in sw:
            scores["Diffusion (SD / Flux / DALL-E)"] += 15.0

    total = sum(scores.values()) or 1.0
    return {k: round((v / total) * 100.0, 1) for k, v in scores.items()}


class ForensicPipeline:
    """Thread-safe forensic inference pipeline for images, batch scans, and live frames."""

    def __init__(self) -> None:
        self.detector = FaceDetector()
        self.classifier = FaceForensicClassifier()

    def analyze_image_file(self, image_path: str, generate_xai: bool = True) -> ImageAnalysisResult:
        """Load image from disk and run full multi-face forensic pipeline."""
        path = Path(image_path)
        if not path.exists():
            return self._error_result(image_path, f"File does not exist: {image_path}")

        # Use imdecode to safely handle Unicode/space paths on Windows
        try:
            raw_bytes = np.fromfile(str(path), dtype=np.uint8)
            bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        except Exception as exc:
            return self._error_result(image_path, f"Failed to read image: {exc}")

        if bgr is None:
            return self._error_result(image_path, "Unsupported or corrupted image format.")

        metadata = inspect_metadata(str(path))
        return self.analyze_bgr(
            bgr=bgr,
            source_path=str(path),
            metadata=metadata,
            generate_xai=generate_xai,
        )

    def analyze_bgr(
        self,
        bgr: np.ndarray,
        source_path: str = "webcam_frame",
        metadata: Optional[MetadataReport] = None,
        generate_xai: bool = True,
        fast_mode: bool = False,
    ) -> ImageAnalysisResult:
        """Analyze an in-memory BGR OpenCV image/frame."""
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if metadata is None:
            metadata = inspect_metadata(None)

        detected_boxes = self.detector.detect(bgr)
        is_fallback = False
        if not detected_boxes:
            is_fallback = True
            detected_boxes = [FaceBox(x=0, y=0, w=w, h=h, confidence=0.0)]

        face_analyses: List[FaceAnalysis] = []
        for idx, box in enumerate(detected_boxes):
            if is_fallback:
                crop_rgb = rgb.copy()
                wide_rgb = None
                full_rgb = None
            else:
                crop_rgb, _ = self.detector.crop_face_with_margin(rgb, box)
                wide_rgb, _ = self.detector.crop_face_with_margin(rgb, box, margin_ratio=0.85)
                face_area_ratio = (box.w * box.h) / float(max(1, w * h))
                full_rgb = rgb if (len(detected_boxes) == 1 and face_area_ratio >= 0.06) else None

            quality = evaluate_face_quality(crop_rgb, box.w, box.h)
            if fast_mode:
                from facetruth.core.models import FrequencyMetrics
                freq = FrequencyMetrics(
                    spectral_anomaly_score=0.0,
                    ela_score=0.0,
                    noise_consistency=85.0,
                    texture_anomaly_score=0.0,
                )
            else:
                freq = analyze_frequency(crop_rgb)

            probs = self.classifier.predict_ensemble(
                crop_rgb=crop_rgb,
                wide_rgb=wide_rgb,
                full_rgb=full_rgb,
                fast_mode=fast_mode,
            )

            art_p = probs.get("Artificial", 0.0)
            df_p = probs.get("Deepfake", 0.0)
            real_p = probs.get("Real", 0.0)
            cf_pct = round(probs.get("cf_score", 0.0) * 100.0, 1)
            sub_pct = round(probs.get("subtype_ai_score", 0.0) * 100.0, 1)

            raw_ai_p = float(np.clip(art_p + df_p, 0.0, 1.0))

            # Physical & spectral calibration (gentle safeguard, never overriding clear neural consensus)
            if not fast_mode:
                if freq.spectral_anomaly_score >= 38.0 and not metadata.has_camera_exif:
                    spec_boost = min(0.075, (freq.spectral_anomaly_score - 35.0) / 65.0 * 0.055)
                    tex_boost = min(0.035, (freq.texture_anomaly_score / 100.0) * 0.035)
                    raw_ai_p = float(np.clip(raw_ai_p + spec_boost + tex_boost, 0.0, 0.99))
                elif metadata.has_camera_exif and raw_ai_p < 0.40:
                    raw_ai_p = float(np.clip(raw_ai_p - 0.03, 0.0, 1.0))

            # Metadata provenance boost when explicit AI generator / C2PA marker is present
            if metadata.ai_software_detected and raw_ai_p < 0.88:
                raw_ai_p = float(np.clip(max(raw_ai_p * 0.65 + 0.35, 0.72), 0.0, 0.99))

            real_p = 1.0 - raw_ai_p
            if (art_p + df_p) > 1e-5:
                ratio = art_p / (art_p + df_p)
                art_p = raw_ai_p * ratio
                df_p = raw_ai_p * (1.0 - ratio)
            else:
                art_p = raw_ai_p * 0.72
                df_p = raw_ai_p * 0.28

            ai_pct = round(raw_ai_p * 100.0, 1)
            human_pct = round(100.0 - ai_pct, 1)
            verdict, verdict_level = _classify_verdict(ai_pct)

            gen_scores = _compute_generator_breakdown(
                art_p, df_p, real_p, freq.spectral_anomaly_score, metadata.ai_software_detected
            )

            # 5-axis forensic radar (0-100: higher = stronger AI / anomaly indicator)
            radar = {
                "Neural AI": ai_pct,
                "Deepfake": round(df_p * 100.0, 1),
                "Spectral": freq.spectral_anomaly_score,
                "ELA Anomaly": freq.ela_score,
                "Skin Smooth": round(max(100.0 - freq.noise_consistency, freq.texture_anomaly_score), 1),
            }

            # Transparent AI-Mistake Forensic Checklist
            checks = []
            if ai_pct >= THRESHOLDS.ai_likely_min:
                checks.append(("Dual-ViT Neural Ensemble", "alert", f"CF {cf_pct:.0f}% • DF {sub_pct:.0f}%"))
            elif ai_pct <= THRESHOLDS.human_likely_max:
                checks.append(("Dual-ViT Neural Ensemble", "ok", f"CF {cf_pct:.0f}% • DF {sub_pct:.0f}%"))
            else:
                checks.append(("Dual-ViT Neural Ensemble", "warn", f"Mixed CF {cf_pct:.0f}% / DF {sub_pct:.0f}%"))

            if freq.spectral_anomaly_score >= 45.0:
                checks.append(("2D FFT Spectral Integrity", "alert", f"HF/Grid Anomaly ({freq.spectral_anomaly_score:.0f}/100)"))
            elif freq.spectral_anomaly_score >= 22.0:
                checks.append(("2D FFT Spectral Integrity", "warn", f"Mild Deviation ({freq.spectral_anomaly_score:.0f}/100)"))
            else:
                checks.append(("2D FFT Spectral Integrity", "ok", f"Natural Roll-off ({freq.spectral_anomaly_score:.0f}/100)"))

            if freq.texture_anomaly_score >= 38.0:
                checks.append(("Skin Pore & Edge Disparity", "alert", f"Smooth/Edge Cue ({freq.texture_anomaly_score:.0f}/100)"))
            elif freq.texture_anomaly_score >= 20.0:
                checks.append(("Skin Pore & Edge Disparity", "warn", f"Slight Smoothing ({freq.texture_anomaly_score:.0f}/100)"))
            else:
                checks.append(("Skin Pore & Edge Disparity", "ok", f"Natural Grain ({freq.texture_anomaly_score:.0f}/100)"))

            if freq.ela_score >= 45.0:
                checks.append(("ELA Compression & Noise", "alert", f"Splice Variance ({freq.ela_score:.0f}/100)"))
            elif freq.ela_score >= 25.0:
                checks.append(("ELA Compression & Noise", "warn", f"JPEG Delta ({freq.ela_score:.0f}/100)"))
            else:
                checks.append(("ELA Compression & Noise", "ok", f"Uniform Residual ({freq.ela_score:.0f}/100)"))

            if metadata.ai_software_detected:
                checks.append(("EXIF / C2PA Provenance", "alert", f"AI Tag: {metadata.ai_software_detected}"))
            elif metadata.has_camera_exif:
                checks.append(("EXIF / C2PA Provenance", "ok", f"{metadata.camera_info}"))
            elif any("Format mismatch" in fl for fl in metadata.flags):
                checks.append(("EXIF / C2PA Provenance", "warn", "Ext Mismatch / No EXIF"))
            else:
                checks.append(("EXIF / C2PA Provenance", "warn", "No Camera EXIF"))

            heatmap_rgb = None
            if generate_xai:
                heatmap_rgb = self.classifier.generate_occlusion_heatmap(crop_rgb, raw_ai_p)

            face_analyses.append(
                FaceAnalysis(
                    face_index=idx,
                    box=box,
                    is_full_frame_fallback=is_fallback,
                    ai_percent=ai_pct,
                    human_percent=human_pct,
                    artificial_percent=round(art_p * 100.0, 1),
                    deepfake_percent=round(df_p * 100.0, 1),
                    verdict=verdict,
                    verdict_level=verdict_level,
                    generator_scores=gen_scores,
                    radar_scores=radar,
                    quality=quality,
                    frequency=freq,
                    crop_rgb=crop_rgb,
                    heatmap_rgb=heatmap_rgb,
                    cf_score=cf_pct,
                    subtype_ai_score=sub_pct,
                    forensic_checks=checks,
                )
            )

        # Aggregate image-level verdict: prioritize highest AI-risk face in group shots
        primary_idx = int(np.argmax([f.ai_percent for f in face_analyses]))
        overall_ai = face_analyses[primary_idx].ai_percent
        overall_human = round(100.0 - overall_ai, 1)
        overall_verdict, overall_level = _classify_verdict(overall_ai)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return ImageAnalysisResult(
            source_path=source_path,
            image_width=w,
            image_height=h,
            inference_ms=elapsed_ms,
            faces=face_analyses,
            metadata=metadata,
            overall_ai_percent=overall_ai,
            overall_human_percent=overall_human,
            overall_verdict=overall_verdict,
            overall_verdict_level=overall_level,
            primary_face_index=primary_idx,
        )

    @staticmethod
    def _error_result(source_path: str, message: str) -> ImageAnalysisResult:
        return ImageAnalysisResult(
            source_path=source_path,
            image_width=0,
            image_height=0,
            inference_ms=0.0,
            faces=[],
            metadata=inspect_metadata(None),
            overall_ai_percent=0.0,
            overall_human_percent=0.0,
            overall_verdict="Error",
            overall_verdict_level="uncertain",
            error=message,
        )
