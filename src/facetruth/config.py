"""Application configuration, model paths, thresholds, and forensic constants."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
DB_PATH = DATA_DIR / "facetruth_history.db"

YUNET_MODEL_REPO = "opencv/face_detection_yunet"
YUNET_MODEL_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_PATH = MODELS_DIR / "yunet" / YUNET_MODEL_FILE

# Primary High-Accuracy Engine: CommunityForensics ViT-Small 384 (2.7M samples, 4,803 generators)
CF_REPO = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
CF_FILE = "onnx/model.onnx"
CF_DIR = MODELS_DIR / "CommunityForensics_v1_1"
CF_MODEL_PATH = CF_DIR / "onnx" / "model.onnx"
CF_CONFIG_PATH = CF_DIR / "config.json"
CF_PREPROC_PATH = CF_DIR / "preprocessor_config.json"

# Secondary Sub-Type Classifier: Artificial vs Deepfake vs Real
SUBTYPE_REPO = "prithivMLmods/AI-vs-Deepfake-vs-Real-ONNX"
SUBTYPE_FILE = "onnx/model_quantized.onnx"
SUBTYPE_DIR = MODELS_DIR / "AI-vs-Deepfake-vs-Real-ONNX"
SUBTYPE_MODEL_PATH = SUBTYPE_DIR / "onnx" / "model_quantized.onnx"
SUBTYPE_CONFIG_PATH = SUBTYPE_DIR / "config.json"


@dataclass(frozen=True)
class ForensicThresholds:
    """Decision thresholds for AI vs Human classification."""

    ai_likely_min: float = 58.0
    human_likely_max: float = 38.0
    min_face_px: int = 48
    face_margin_ratio: float = 0.55  # Generous portrait context (hair, skin, lighting)
    webcam_ema_alpha: float = 0.30


THRESHOLDS = ForensicThresholds()


def ensure_app_dirs() -> None:
    """Create required local directories if they do not exist."""
    for directory in (MODELS_DIR, DATA_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
