"""Data models for FaceTruth AI forensic analysis results."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class FaceBox:
    """Detected face bounding box and 5-point landmarks."""

    x: int
    y: int
    w: int
    h: int
    confidence: float
    landmarks: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class QualityMetrics:
    """Image/face quality and geometric consistency checks."""

    overall_score: float          # 0-100
    sharpness_score: float        # 0-100 (Laplacian variance mapped)
    exposure_score: float         # 0-100
    resolution_ok: bool
    face_width: int
    face_height: int
    warnings: List[str] = field(default_factory=list)


@dataclass
class FrequencyMetrics:
    """Frequency-domain, texture, and noise forensic indicators."""

    spectral_anomaly_score: float  # 0-100 (higher = more synthetic grid/cutoff/ringing anomaly)
    ela_score: float               # 0-100 (Error Level Analysis variance anomaly)
    noise_consistency: float       # 0-100 (natural sensor noise consistency)
    texture_anomaly_score: float = 0.0  # 0-100 (airbrushed skin vs hyper-sharp edges / chroma decoupling)
    fft_preview: Optional[np.ndarray] = None   # RGB uint8 visualization
    ela_preview: Optional[np.ndarray] = None   # RGB uint8 visualization


@dataclass
class MetadataReport:
    """EXIF, PNG chunk, and provenance inspection report."""

    file_format: str
    has_camera_exif: bool
    camera_info: str
    ai_software_detected: Optional[str]
    flags: List[str] = field(default_factory=list)
    integrity_score: float = 50.0  # 0-100 (higher = more authentic provenance)
    raw_tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class FaceAnalysis:
    """Complete forensic analysis for a single detected face (or full-frame fallback)."""

    face_index: int
    box: FaceBox
    is_full_frame_fallback: bool
    ai_percent: float              # 0-100
    human_percent: float           # 0-100 (always 100 - ai_percent)
    artificial_percent: float      # Pure generative AI component (0-100)
    deepfake_percent: float        # Face manipulation / swap component (0-100)
    verdict: str                   # "Likely AI-Generated" | "Inconclusive / Edited" | "Likely Real Human"
    verdict_level: str             # "ai" | "uncertain" | "human"
    generator_scores: Dict[str, float]  # Breakdown across Human, Diffusion/Flux/MJ, Deepfake, GAN
    radar_scores: Dict[str, float]      # 5-axis forensic spider scores (0-100)
    quality: QualityMetrics
    frequency: FrequencyMetrics
    crop_rgb: Optional[np.ndarray] = None
    heatmap_rgb: Optional[np.ndarray] = None
    cf_score: float = 0.0
    subtype_ai_score: float = 0.0
    forensic_checks: List[Tuple[str, str, str]] = field(default_factory=list)  # (title, status: ok|warn|alert, detail)


@dataclass
class ImageAnalysisResult:
    """Top-level forensic report for an image or video frame."""

    source_path: str
    image_width: int
    image_height: int
    inference_ms: float
    faces: List[FaceAnalysis]
    metadata: MetadataReport
    overall_ai_percent: float
    overall_human_percent: float
    overall_verdict: str
    overall_verdict_level: str
    primary_face_index: int = 0
    error: Optional[str] = None
