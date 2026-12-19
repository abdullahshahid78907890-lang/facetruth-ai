"""Dedicated Live Surveillance Cyber Forensics page with 30 FPS tracking and SOC telemetry."""

from typing import List, Optional
import numpy as np
import qtawesome as qta
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from facetruth.core.models import FaceBox, ImageAnalysisResult
from facetruth.core.pipeline import ForensicPipeline
from facetruth.services.worker import WebcamThread
from facetruth.ui.widgets.canvas import InteractiveImageCanvas
from facetruth.ui.widgets.cyber_gauges import (
    CyberHeroGauge,
    LiveSparklineWidget,
    MiniCircleGauge,
)


class LiveCameraPage(QWidget):
    """Real-time face tracking and AI vs Human surveillance console."""

    snapshot_captured = pyqtSignal(object)

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.pipeline: Optional[ForensicPipeline] = None
        self._thread: Optional[WebcamThread] = None

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        # Left Video Viewport Card
        left = QFrame()
        left.setObjectName("ViewportCard")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(12, 12, 12, 12)
        ll.setSpacing(10)

        bar = QHBoxLayout()
        bar.setSpacing(8)

        self.combo_cam = QComboBox()
        self.combo_cam.addItems(["Camera 0", "Camera 1", "Camera 2"])

        self.chk_mirror = QCheckBox("Mirror")
        self.chk_mirror.setChecked(True)
        self.chk_mirror.toggled.connect(self._on_mirror_toggled)

        self.btn_snap = QPushButton("  Snapshot")
        self.btn_snap.setCursor(Qt.PointingHandCursor)
        self.btn_snap.setIcon(qta.icon("fa5s.camera", color="#00E5FF"))
        self.btn_snap.setEnabled(False)
        self.btn_snap.clicked.connect(self._take_snapshot)

        self.btn_toggle = QPushButton("  Start Feed")
        self.btn_toggle.setObjectName("CyberSuccess")
        self.btn_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_toggle.setIcon(qta.icon("fa5s.play", color="white"))
        self.btn_toggle.clicked.connect(self.toggle_camera)

        bar.addWidget(self.combo_cam)
        bar.addWidget(self.chk_mirror)
        bar.addStretch()
        bar.addWidget(self.btn_snap)
        bar.addWidget(self.btn_toggle)
        ll.addLayout(bar)

        self.canvas = InteractiveImageCanvas(placeholder_mode="camera")
        ll.addWidget(self.canvas, 1)

        foot = QHBoxLayout()
        self.lbl_fps = QLabel("FPS: --")
        self.lbl_fps.setObjectName("MonoPill")
        self.lbl_faces = QLabel("TARGETS: 0")
        self.lbl_faces.setObjectName("MonoPill")
        foot.addWidget(self.lbl_fps)
        foot.addSpacing(8)
        foot.addWidget(self.lbl_faces)
        foot.addStretch()
        ll.addLayout(foot)

        root.addWidget(left, 6)

        # Right Cyber Telemetry Column
        right = QVBoxLayout()
        right.setSpacing(12)

        self.hero_gauge = CyberHeroGauge()
        right.addWidget(self.hero_gauge)

        mini_row = QHBoxLayout()
        mini_row.setSpacing(12)
        self.mini_sharp = MiniCircleGauge("Sharpness", "#00E5FF")
        self.mini_light = MiniCircleGauge("Exposure", "#00E676")
        mini_row.addWidget(self.mini_sharp)
        mini_row.addWidget(self.mini_light)
        right.addLayout(mini_row)

        self.sparkline = LiveSparklineWidget()
        right.addWidget(self.sparkline, 1)

        root.addLayout(right, 4)

    def set_pipeline(self, pipeline: ForensicPipeline) -> None:
        self.pipeline = pipeline

    def toggle_camera(self) -> None:
        if self._thread is not None:
            self.stop_camera()
            return
        if self.pipeline is None:
            QMessageBox.information(self, "Initializing", "ONNX forensic models are still loading.")
            return

        cam_idx = self.combo_cam.currentIndex()
        self._thread = WebcamThread(self.pipeline, camera_index=cam_idx, mirror=self.chk_mirror.isChecked())
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.error.connect(self._on_error)
        self._thread.start()

        self.btn_toggle.setText("  Stop Feed")
        self.btn_toggle.setObjectName("CyberDanger")
        self.btn_toggle.setIcon(qta.icon("fa5s.stop", color="white"))
        self.btn_toggle.style().unpolish(self.btn_toggle)
        self.btn_toggle.style().polish(self.btn_toggle)
        self.btn_snap.setEnabled(True)
        self.sparkline.clear()

    def stop_camera(self) -> None:
        if self._thread is not None:
            self._thread.stop()
            self._thread.wait(1500)
            self._thread = None

        self.btn_toggle.setText("  Start Feed")
        self.btn_toggle.setObjectName("CyberSuccess")
        self.btn_toggle.setIcon(qta.icon("fa5s.play", color="white"))
        self.btn_toggle.style().unpolish(self.btn_toggle)
        self.btn_toggle.style().polish(self.btn_toggle)
        self.btn_snap.setEnabled(False)
        self.lbl_fps.setText("FPS: --")
        self.lbl_faces.setText("TARGETS: 0")

    def _on_mirror_toggled(self, checked: bool) -> None:
        if self._thread is not None:
            self._thread.set_mirror(checked)

    def _on_frame(
        self,
        rgb: np.ndarray,
        boxes: List[FaceBox],
        result: Optional[ImageAnalysisResult],
        fps: float,
    ) -> None:
        self.canvas.set_live_frame(rgb, boxes, result)
        self.lbl_fps.setText(f"FPS: {fps:.1f}")
        self.lbl_faces.setText(f"TARGETS: {len(boxes)}")

        if result and result.faces and boxes:
            face = result.faces[result.primary_face_index]
            self.hero_gauge.set_scores(
                result.overall_ai_percent,
                result.overall_human_percent,
                result.overall_verdict_level,
                face.artificial_percent,
                face.deepfake_percent,
            )
            self.mini_sharp.set_value(face.quality.sharpness_score, "#00E5FF")
            self.mini_light.set_value(face.quality.exposure_score, "#00E676")
            self.sparkline.push_human_score(result.overall_human_percent)
        elif not boxes:
            self.hero_gauge.reset()
            self.mini_sharp.set_value(None)
            self.mini_light.set_value(None)

    def _on_error(self, msg: str) -> None:
        self.stop_camera()
        QMessageBox.warning(self, "Camera Error", msg)

    def _take_snapshot(self) -> None:
        if self._thread is None:
            return
        bgr = self._thread.latest_bgr_copy()
        if bgr is not None:
            self.stop_camera()
            self.snapshot_captured.emit(bgr)
