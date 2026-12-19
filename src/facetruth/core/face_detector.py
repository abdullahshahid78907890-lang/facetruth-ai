"""Face detection, 5-landmark geometric validation, and portrait context cropping using OpenCV YuNet."""

from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

from facetruth.config import THRESHOLDS, YUNET_MODEL_FILE, YUNET_MODEL_PATH, YUNET_MODEL_REPO
from facetruth.core.models import FaceBox


def ensure_yunet_model(model_path: Path = YUNET_MODEL_PATH) -> Path:
    """Ensure the YuNet ONNX face detector file exists locally, downloading if missing."""
    if model_path.exists():
        return model_path
    from huggingface_hub import hf_hub_download

    model_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=YUNET_MODEL_REPO,
        filename=YUNET_MODEL_FILE,
        local_dir=str(model_path.parent),
    )
    return Path(downloaded)


def _is_valid_face_geometry(box: FaceBox) -> bool:
    """Validate bounding box aspect ratio and 5-point facial landmark geometry."""
    if box.w < 32 or box.h < 32:
        return False
    aspect = box.w / float(max(1, box.h))
    if not (0.50 <= aspect <= 1.45):
        return False

    if len(box.landmarks) == 5:
        re_x, re_y = box.landmarks[0]
        le_x, le_y = box.landmarks[1]
        nose_x, nose_y = box.landmarks[2]
        rm_x, rm_y = box.landmarks[3]
        lm_x, lm_y = box.landmarks[4]

        # All landmarks must fall reasonably near the face box
        margin_x, margin_y = box.w * 0.15, box.h * 0.15
        for lx, ly in box.landmarks:
            if not (box.x - margin_x <= lx <= box.x + box.w + margin_x):
                return False
            if not (box.y - margin_y <= ly <= box.y + box.h + margin_y):
                return False

        eye_dist = float(np.hypot(le_x - re_x, le_y - re_y))
        mouth_dist = float(np.hypot(lm_x - rm_x, lm_y - rm_y))
        eye_y = 0.5 * (re_y + le_y)
        mouth_y = 0.5 * (rm_y + lm_y)

        # Eyes must be separated meaningfully and clearly above mouth; nose in between
        if eye_dist < box.w * 0.18:
            return False
        if mouth_dist < box.w * 0.12:
            return False
        if mouth_y <= eye_y + box.h * 0.16:
            return False
        if not (eye_y - box.h * 0.05 <= nose_y <= mouth_y + box.h * 0.05):
            return False

    return True


class FaceDetector:
    """Multi-face detector backed by OpenCV FaceDetectorYN (YuNet) with strict geometric filtering."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        score_threshold: float = 0.72,
        nms_threshold: float = 0.30,
        top_k: int = 20,
    ) -> None:
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.model_path = ensure_yunet_model(model_path or YUNET_MODEL_PATH)
        self._detector: Optional[cv2.FaceDetectorYN] = None

    def _get_yunet(self, width: int, height: int) -> cv2.FaceDetectorYN:
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (width, height),
                self.score_threshold,
                self.nms_threshold,
                self.top_k,
            )
        else:
            self._detector.setInputSize((width, height))
        return self._detector

    def detect(self, bgr_image: np.ndarray) -> List[FaceBox]:
        """Detect validated human/synthetic faces sorted from largest area to smallest."""
        if bgr_image is None or bgr_image.size == 0:
            return []

        h, w = bgr_image.shape[:2]
        max_dim = 1280
        scale = 1.0
        det_img = bgr_image
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            det_img = cv2.resize(
                bgr_image,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        dh, dw = det_img.shape[:2]
        faces: List[FaceBox] = []

        try:
            detector = self._get_yunet(dw, dh)
            _, raw_faces = detector.detect(det_img)
            if raw_faces is not None:
                for row in raw_faces:
                    bx, by, bw, bh = row[:4] / scale
                    x1 = max(0, int(round(bx)))
                    y1 = max(0, int(round(by)))
                    x2 = min(w, int(round(bx + bw)))
                    y2 = min(h, int(round(by + bh)))
                    cw, ch = max(1, x2 - x1), max(1, y2 - y1)
                    landmarks = [
                        (float(row[4] / scale), float(row[5] / scale)),
                        (float(row[6] / scale), float(row[7] / scale)),
                        (float(row[8] / scale), float(row[9] / scale)),
                        (float(row[10] / scale), float(row[11] / scale)),
                        (float(row[12] / scale), float(row[13] / scale)),
                    ]
                    conf = float(row[14])
                    candidate = FaceBox(x=x1, y=y1, w=cw, h=ch, confidence=conf, landmarks=landmarks)
                    if _is_valid_face_geometry(candidate):
                        faces.append(candidate)
        except Exception:
            faces = []

        faces.sort(key=lambda f: f.w * f.h, reverse=True)

        # Suppress weak phantom sub-detections (<22% area of main face unless very high confidence)
        if len(faces) > 1:
            main_area = faces[0].w * faces[0].h
            faces = [
                f
                for i, f in enumerate(faces)
                if i == 0 or (f.w * f.h) >= 0.22 * main_area or f.confidence >= 0.90
            ]

        return faces

    @staticmethod
    def crop_face_with_margin(
        rgb_image: np.ndarray,
        box: FaceBox,
        margin_ratio: float = THRESHOLDS.face_margin_ratio,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Crop face with extra context margin (hairline, ears, jawline) for forensic cues."""
        h, w = rgb_image.shape[:2]
        pad_x = int(box.w * margin_ratio)
        pad_y = int(box.h * margin_ratio)

        x1 = max(0, box.x - pad_x)
        y1 = max(0, box.y - int(pad_y * 1.15))
        x2 = min(w, box.x + box.w + pad_x)
        y2 = min(h, box.y + box.h + pad_y)

        crop = rgb_image[y1:y2, x1:x2]
        return crop.copy(), (x1, y1, x2, y2)
