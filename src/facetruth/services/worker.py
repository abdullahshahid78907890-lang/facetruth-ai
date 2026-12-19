"""Async Qt workers for image scans, batch scans, and decoupled 30 FPS live camera studio."""

from pathlib import Path
import threading
import time
from typing import List, Optional
import cv2
import numpy as np
from PyQt5.QtCore import QObject, QRunnable, QThread, pyqtSignal

from facetruth.config import THRESHOLDS
from facetruth.core.models import FaceBox, ImageAnalysisResult
from facetruth.core.pipeline import ForensicPipeline


class PipelineInitWorker(QRunnable):
    """Loads ONNX models off the UI thread during startup."""

    class Signals(QObject):
        ready = pyqtSignal(object)
        failed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.signals = self.Signals()

    def run(self) -> None:
        try:
            pipeline = ForensicPipeline()
            self.signals.ready.emit(pipeline)
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class ImageScanWorker(QRunnable):
    """Runs single-image forensic pipeline in QThreadPool."""

    class Signals(QObject):
        finished = pyqtSignal(object)
        failed = pyqtSignal(str)

    def __init__(self, pipeline: ForensicPipeline, image_path: str, generate_xai: bool = True) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.image_path = image_path
        self.generate_xai = generate_xai
        self.signals = self.Signals()

    def run(self) -> None:
        try:
            res = self.pipeline.analyze_image_file(self.image_path, generate_xai=self.generate_xai)
            self.signals.finished.emit(res)
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class BgrScanWorker(QRunnable):
    """Runs forensic pipeline on an in-memory BGR frame (clipboard paste or webcam snapshot)."""

    class Signals(QObject):
        finished = pyqtSignal(object, object)  # (bgr, ImageAnalysisResult)
        failed = pyqtSignal(str)

    def __init__(self, pipeline: ForensicPipeline, bgr: np.ndarray, source_name: str) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.bgr = bgr.copy()
        self.source_name = source_name
        self.signals = self.Signals()

    def run(self) -> None:
        try:
            res = self.pipeline.analyze_bgr(self.bgr, source_path=self.source_name, generate_xai=True)
            self.signals.finished.emit(self.bgr, res)
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class BatchScanThread(QThread):
    """Scans a list of image files sequentially with live progress updates."""

    progress = pyqtSignal(int, int, str)
    item_done = pyqtSignal(object)
    completed = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, pipeline: ForensicPipeline, file_paths: List[str]) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.file_paths = file_paths
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        results: List[ImageAnalysisResult] = []
        total = len(self.file_paths)
        try:
            for idx, path in enumerate(self.file_paths, start=1):
                if self._cancelled:
                    break
                self.progress.emit(idx, total, Path(path).name)
                res = self.pipeline.analyze_image_file(path, generate_xai=False)
                results.append(res)
                self.item_done.emit(res)
            self.completed.emit(results)
        except Exception as exc:
            self.failed.emit(str(exc))


class WebcamThread(QThread):
    """Decoupled 30 FPS camera capture + real-time YuNet tracking + async ViT classification."""

    frame_ready = pyqtSignal(object, object, object, float)  # (rgb_frame, boxes, latest_result, fps)
    error = pyqtSignal(str)

    def __init__(self, pipeline: ForensicPipeline, camera_index: int = 0, mirror: bool = True) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.camera_index = camera_index
        self.mirror = mirror
        self._running = True
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_result: Optional[ImageAnalysisResult] = None
        self._ema_ai: Optional[float] = None

    def set_mirror(self, mirror: bool) -> None:
        self.mirror = mirror

    def latest_bgr_copy(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_bgr is None else self._latest_bgr.copy()

    def stop(self) -> None:
        self._running = False

    def _inference_loop(self) -> None:
        """Background loop classifying the freshest camera frame without blocking capture FPS."""
        while self._running:
            frame = self.latest_bgr_copy()
            if frame is None:
                time.sleep(0.03)
                continue

            try:
                res = self.pipeline.analyze_bgr(
                    frame, source_path="Live Camera", generate_xai=False, fast_mode=True
                )
                real_faces = [f for f in res.faces if not f.is_full_frame_fallback]
                if real_faces:
                    raw_ai = res.overall_ai_percent
                    if self._ema_ai is None:
                        self._ema_ai = raw_ai
                    else:
                        a = THRESHOLDS.webcam_ema_alpha
                        self._ema_ai = a * raw_ai + (1.0 - a) * self._ema_ai
                    smoothed = round(float(np.clip(self._ema_ai, 0.0, 100.0)), 1)
                    res.overall_ai_percent = smoothed
                    res.overall_human_percent = round(100.0 - smoothed, 1)
                    if smoothed >= THRESHOLDS.ai_likely_min:
                        res.overall_verdict, res.overall_verdict_level = "Likely AI-Generated", "ai"
                    elif smoothed <= THRESHOLDS.human_likely_max:
                        res.overall_verdict, res.overall_verdict_level = "Likely Real Human", "human"
                    else:
                        res.overall_verdict, res.overall_verdict_level = "Inconclusive / Edited", "uncertain"
                else:
                    self._ema_ai = None

                with self._lock:
                    self._latest_result = res
            except Exception:
                pass
            time.sleep(0.08)

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error.emit(
                f"Camera #{self.camera_index} open nahi ho saka. Camera connected hone aur Windows permissions check karein."
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        inf_thread = threading.Thread(target=self._inference_loop, daemon=True)
        inf_thread.start()

        prev_t = time.perf_counter()
        fps = 0.0
        try:
            while self._running:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    self.msleep(15)
                    continue

                if self.mirror:
                    bgr = cv2.flip(bgr, 1)

                with self._lock:
                    self._latest_bgr = bgr
                    res_snap = self._latest_result

                # Real-time YuNet face tracking on every display frame (~6-10ms)
                boxes: List[FaceBox] = self.pipeline.detector.detect(bgr)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                now = time.perf_counter()
                dt = max(1e-4, now - prev_t)
                prev_t = now
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                self.frame_ready.emit(rgb, boxes, res_snap, round(fps, 1))
                self.msleep(10)
        finally:
            self._running = False
            inf_thread.join(timeout=1.0)
            cap.release()
