"""Main FaceTruth AI Cyber Security Operations Center (SOC) Console Window."""

import json
import os
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
import qtawesome as qta
from PyQt5.QtCore import QSize, QThreadPool, Qt
from PyQt5.QtGui import QIcon, QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QShortcut,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from facetruth import __app_name__, __version__
from facetruth.config import REPORTS_DIR, ensure_app_dirs
from facetruth.core.models import FaceAnalysis, ImageAnalysisResult
from facetruth.core.pipeline import ForensicPipeline
from facetruth.services.database import HistoryDatabase
from facetruth.services.report_pdf import export_forensic_pdf
from facetruth.services.worker import BgrScanWorker, ImageScanWorker, PipelineInitWorker
from facetruth.ui.pages_batch_history import BatchScannerPage, HistoryPage
from facetruth.ui.pages_live_camera import LiveCameraPage
from facetruth.ui.styles import CYBER_QSS
from facetruth.ui.widgets.canvas import InteractiveImageCanvas
from facetruth.ui.widgets.cyber_gauges import (
    CyberHeroGauge,
    CyberRadarCard,
    ForensicChecksCard,
    MiniCircleGauge,
)


def _crop_to_icon(rgb: np.ndarray, size: int = 24) -> QIcon:
    rgb_c = np.ascontiguousarray(rgb)
    h, w, ch = rgb_c.shape
    qimg = QImage(rgb_c.data, w, h, ch * w, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg.copy()).scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    return QIcon(pix)


class MainWindow(QMainWindow):
    """Cyber Forensics SOC console for Dual-ViT AI vs Human face detection."""

    def __init__(self) -> None:
        super().__init__()
        ensure_app_dirs()
        self.setWindowTitle(f"{__app_name__} // Cyber Forensics SOC v{__version__}")
        self.resize(1320, 820)
        self.setMinimumSize(1080, 700)
        self.setStyleSheet(CYBER_QSS)

        self.pool = QThreadPool.globalInstance()
        self.db = HistoryDatabase()
        self.pipeline: Optional[ForensicPipeline] = None
        self.current_result: Optional[ImageAnalysisResult] = None
        self.current_bgr: Optional[np.ndarray] = None
        self._face_pills: List[QPushButton] = []

        self._build_ui()
        self._bind_shortcuts()
        self._init_pipeline_async()

    def _build_ui(self) -> None:
        root_w = QWidget()
        self.setCentralWidget(root_w)
        outer = QHBoxLayout(root_w)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 1. LEFT TACTICAL NAVIGATION RAIL
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(252)
        sb_l = QVBoxLayout(sidebar)
        sb_l.setContentsMargins(14, 18, 14, 14)
        sb_l.setSpacing(6)

        brand_row = QHBoxLayout()
        logo_lbl = QLabel()
        logo_lbl.setPixmap(qta.icon("fa5s.user-shield", color="#00E5FF").pixmap(26, 26))
        logo_lbl.setStyleSheet("background: transparent;")
        brand_txt = QVBoxLayout()
        brand_txt.setSpacing(1)
        b_title = QLabel("FACETRUTH")
        b_title.setObjectName("BrandTitle")
        b_tag = QLabel("CYBER FORENSICS SOC")
        b_tag.setObjectName("BrandTag")
        brand_txt.addWidget(b_title)
        brand_txt.addWidget(b_tag)
        brand_row.addWidget(logo_lbl)
        brand_row.addSpacing(10)
        brand_row.addLayout(brand_txt)
        brand_row.addStretch()
        sb_l.addLayout(brand_row)
        sb_l.addSpacing(18)

        sec_ops = QLabel("OPERATIONS")
        sec_ops.setObjectName("SectionHdr")
        sb_l.addWidget(sec_ops)
        sb_l.addSpacing(4)

        self.nav_buttons: list[QPushButton] = []
        nav_specs = [
            ("  Image Forensics", "fa5s.crosshairs", 0),
            ("  Live Surveillance", "fa5s.video", 1),
            ("  Batch Triage", "fa5s.layer-group", 2),
            ("  Audit Ledger", "fa5s.database", 3),
        ]
        for label, icon_name, idx in nav_specs:
            btn = QPushButton(label)
            btn.setObjectName("SidebarNav")
            btn.setIcon(qta.icon(icon_name, color="#00E5FF" if idx == 0 else "#8292A9"))
            btn.setProperty("active", "true" if idx == 0 else "false")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _, i=idx: self._switch_page(i))
            self.nav_buttons.append(btn)
            sb_l.addWidget(btn)

        sb_l.addStretch()

        # Compact SOC Engine Telemetry Box at bottom of rail
        eng_box = QFrame()
        eng_box.setObjectName("EngineTelemetryBox")
        eb_l = QVBoxLayout(eng_box)
        eb_l.setContentsMargins(10, 10, 10, 10)
        eb_l.setSpacing(5)

        eb_hdr = QHBoxLayout()
        eb_ico = QLabel()
        eb_ico.setPixmap(qta.icon("fa5s.microchip", color="#00E5FF").pixmap(13, 13))
        eb_ico.setStyleSheet("background: transparent;")
        eb_t = QLabel("NEURAL ENGINE")
        eb_t.setObjectName("SectionHdr")
        eb_hdr.addWidget(eb_ico)
        eb_hdr.addSpacing(5)
        eb_hdr.addWidget(eb_t)
        eb_hdr.addStretch()
        eb_l.addLayout(eb_hdr)

        self.lbl_sidebar_models = QLabel("CF-ViT-384 + DF-ViT-224\nYuNet-2023 • Multi-TTA")
        self.lbl_sidebar_models.setStyleSheet(
            "color: #8494AA; font-family: 'Consolas'; font-size: 10px; line-height: 1.35; background: transparent;"
        )
        eb_l.addWidget(self.lbl_sidebar_models)
        sb_l.addWidget(eng_box)

        outer.addWidget(sidebar)

        # 2. MAIN WORKSPACE COLUMN
        content_col = QVBoxLayout()
        content_col.setContentsMargins(0, 0, 0, 0)
        content_col.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(58)
        tb_l = QHBoxLayout(topbar)
        tb_l.setContentsMargins(16, 10, 16, 10)
        tb_l.setSpacing(8)

        self.lbl_page_title = QLabel("Image Forensics")
        self.lbl_page_title.setObjectName("PageTitle")

        self.lbl_engine = QLabel("  INITIALIZING")
        self.lbl_engine.setStyleSheet(
            "color: #FFB300; background-color: #2B1E05; border: 1px solid #92600A; "
            "border-radius: 5px; font-family: 'Consolas'; font-size: 10.5px; font-weight: 700; padding: 4px 10px;"
        )

        self.lbl_file_pill = QLabel("NO TARGET LOADED")
        self.lbl_file_pill.setObjectName("MonoPill")

        self.btn_paste = QPushButton("  Paste")
        self.btn_paste.setCursor(Qt.PointingHandCursor)
        self.btn_paste.setIcon(qta.icon("fa5s.paste", color="#CBD5E1"))
        self.btn_paste.clicked.connect(self._paste_clipboard)

        self.btn_pdf = QPushButton("  PDF")
        self.btn_pdf.setCursor(Qt.PointingHandCursor)
        self.btn_pdf.setIcon(qta.icon("fa5s.file-pdf", color="#FF2E54"))
        self.btn_pdf.setEnabled(False)
        self.btn_pdf.clicked.connect(self._export_pdf)

        self.btn_json = QPushButton("  JSON")
        self.btn_json.setCursor(Qt.PointingHandCursor)
        self.btn_json.setIcon(qta.icon("fa5s.file-code", color="#00E5FF"))
        self.btn_json.setEnabled(False)
        self.btn_json.clicked.connect(self._export_json)

        self.btn_upload = QPushButton("  Load Target")
        self.btn_upload.setObjectName("CyberPrimary")
        self.btn_upload.setCursor(Qt.PointingHandCursor)
        self.btn_upload.setIcon(qta.icon("fa5s.cloud-upload-alt", color="white"))
        self.btn_upload.clicked.connect(self._choose_image)

        tb_l.addWidget(self.lbl_page_title)
        tb_l.addSpacing(8)
        tb_l.addWidget(self.lbl_engine)
        tb_l.addSpacing(6)
        tb_l.addWidget(self.lbl_file_pill, 1)
        tb_l.addWidget(self.btn_paste)
        tb_l.addWidget(self.btn_pdf)
        tb_l.addWidget(self.btn_json)
        tb_l.addWidget(self.btn_upload)
        content_col.addWidget(topbar)

        self.pages = QStackedWidget()
        self.analyze_page = self._build_analyze_page()
        self.camera_page = LiveCameraPage()
        self.camera_page.snapshot_captured.connect(self._analyze_snapshot)
        self.batch_page = BatchScannerPage(self.db)
        self.batch_page.inspect_requested.connect(self._open_from_subpage)
        self.history_page = HistoryPage(self.db)
        self.history_page.inspect_requested.connect(self._open_from_subpage)

        self.pages.addWidget(self.analyze_page)
        self.pages.addWidget(self.camera_page)
        self.pages.addWidget(self.batch_page)
        self.pages.addWidget(self.history_page)
        content_col.addWidget(self.pages, 1)

        outer.addLayout(content_col, 1)

    def _build_analyze_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(14)

        # Left Media Viewport
        left_card = QFrame()
        left_card.setObjectName("ViewportCard")
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(12, 12, 12, 12)
        ll.setSpacing(8)

        lens_bar = QHBoxLayout()
        self.lbl_scan_status = QLabel("TARGET VIEWPORT")
        self.lbl_scan_status.setObjectName("SectionHdr")
        lens_bar.addWidget(self.lbl_scan_status)
        lens_bar.addStretch()

        self.lens_buttons: dict[str, QPushButton] = {}
        lens_specs = (
            (InteractiveImageCanvas.LENS_ORIGINAL, " Original", "fa5s.eye"),
            (InteractiveImageCanvas.LENS_HEATMAP, " Heatmap", "fa5s.fire"),
            (InteractiveImageCanvas.LENS_FFT, " 2D FFT", "fa5s.wave-square"),
            (InteractiveImageCanvas.LENS_ELA, " ELA", "fa5s.th"),
        )
        for mode, text, ico_name in lens_specs:
            b = QPushButton(text)
            b.setObjectName("LensPill")
            b.setCursor(Qt.PointingHandCursor)
            is_act = mode == InteractiveImageCanvas.LENS_ORIGINAL
            b.setIcon(qta.icon(ico_name, color="#00E5FF" if is_act else "#8494AA"))
            b.setProperty("active", "true" if is_act else "false")
            b.clicked.connect(lambda _, m=mode: self._set_lens(m))
            self.lens_buttons[mode] = b
            lens_bar.addWidget(b)
        ll.addLayout(lens_bar)

        self.canvas = InteractiveImageCanvas(placeholder_mode="upload")
        self.canvas.file_dropped.connect(self.analyze_file)
        self.canvas.upload_requested.connect(self._choose_image)
        self.canvas.face_selected.connect(self._select_face)
        ll.addWidget(self.canvas, 1)

        # Bottom subject selector strip
        self.face_bar = QHBoxLayout()
        self.face_bar.setSpacing(6)
        self.lbl_face_count = QLabel("Ready for biometric face extraction")
        self.lbl_face_count.setObjectName("Muted")
        self.face_bar.addWidget(self.lbl_face_count)
        self.face_bar.addStretch()
        ll.addLayout(self.face_bar)

        lay.addWidget(left_card, 11)

        # Right Cyber Telemetry Console
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        self.hero_gauge = CyberHeroGauge()
        right_col.addWidget(self.hero_gauge, 3)

        mini_row = QHBoxLayout()
        mini_row.setSpacing(10)
        self.mini_quality = MiniCircleGauge("Face Quality", "#00E5FF")
        self.mini_spectral = MiniCircleGauge("Spectral Trust", "#00E676")
        self.mini_integrity = MiniCircleGauge("Provenance", "#FFB300")
        mini_row.addWidget(self.mini_quality)
        mini_row.addWidget(self.mini_spectral)
        mini_row.addWidget(self.mini_integrity)
        right_col.addLayout(mini_row, 2)

        self.radar_card = CyberRadarCard()
        right_col.addWidget(self.radar_card, 3)

        self.checks_card = ForensicChecksCard()
        right_col.addWidget(self.checks_card, 2)

        lay.addLayout(right_col, 9)
        return page

    def _bind_shortcuts(self) -> None:
        paste_sc = QShortcut(QKeySequence("Ctrl+V"), self)
        paste_sc.activated.connect(self._paste_clipboard)

    def _init_pipeline_async(self) -> None:
        self.btn_upload.setEnabled(False)
        worker = PipelineInitWorker()
        worker.signals.ready.connect(self._on_pipeline_ready)
        worker.signals.failed.connect(self._on_pipeline_failed)
        self.pool.start(worker)

    def _on_pipeline_ready(self, pipeline: ForensicPipeline) -> None:
        self.pipeline = pipeline
        self.camera_page.set_pipeline(pipeline)
        self.batch_page.set_pipeline(pipeline)
        self.btn_upload.setEnabled(True)
        self.lbl_engine.setText("● ONLINE")
        self.lbl_engine.setStyleSheet(
            "color: #00E676; background-color: #052B20; border: 1px solid #059669; "
            "border-radius: 5px; font-family: 'Consolas'; font-size: 10.5px; font-weight: 700; padding: 4px 10px;"
        )

    def _on_pipeline_failed(self, err: str) -> None:
        self.lbl_engine.setText("● OFFLINE")
        self.lbl_engine.setStyleSheet(
            "color: #FF2E54; background-color: #360916; border: 1px solid #E11D48; "
            "border-radius: 5px; font-family: 'Consolas'; font-size: 10.5px; font-weight: 700; padding: 4px 10px;"
        )
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QMessageBox.critical(self, "Initialization Error", f"Failed to load ONNX models:\n{err}")

    def _switch_page(self, index: int) -> None:
        titles = ["Image Forensics", "Live Surveillance", "Batch Triage", "Audit Ledger"]
        icons = ["fa5s.crosshairs", "fa5s.video", "fa5s.layer-group", "fa5s.database"]
        for i, btn in enumerate(self.nav_buttons):
            active = i == index
            btn.setProperty("active", "true" if active else "false")
            btn.setIcon(qta.icon(icons[i], color="#00E5FF" if active else "#8292A9"))
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if index != 1:
            self.camera_page.stop_camera()
        if index == 3:
            self.history_page.refresh()

        self.lbl_page_title.setText(titles[index])
        self.pages.setCurrentIndex(index)

    def _set_lens(self, mode: str) -> None:
        ico_map = {
            InteractiveImageCanvas.LENS_ORIGINAL: "fa5s.eye",
            InteractiveImageCanvas.LENS_HEATMAP: "fa5s.fire",
            InteractiveImageCanvas.LENS_FFT: "fa5s.wave-square",
            InteractiveImageCanvas.LENS_ELA: "fa5s.th",
        }
        for m, b in self.lens_buttons.items():
            act = m == mode
            b.setProperty("active", "true" if act else "false")
            b.setIcon(qta.icon(ico_map[m], color="#00E5FF" if act else "#8494AA"))
            b.style().unpolish(b)
            b.style().polish(b)
        self.canvas.set_lens_mode(mode)

    def _choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Target Portrait or Image",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tiff)",
        )
        if path:
            self._switch_page(0)
            self.analyze_file(path)

    def _open_from_subpage(self, path: str) -> None:
        self._switch_page(0)
        self.analyze_file(path)

    def _paste_clipboard(self) -> None:
        if self.pipeline is None:
            return
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            QMessageBox.information(self, "Clipboard Empty", "Copy an image first, then press Ctrl+V.")
            return
        qimg = qimg.convertToFormat(QImage.Format_RGB888)
        w, h = qimg.width(), qimg.height()
        ptr = qimg.bits()
        ptr.setsize(qimg.byteCount())
        rgb = np.array(ptr, dtype=np.uint8).reshape((h, qimg.bytesPerLine()))[:, : w * 3].reshape((h, w, 3)).copy()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self._switch_page(0)
        self._analyze_bgr_async(bgr, "Clipboard")

    def _analyze_snapshot(self, bgr: np.ndarray) -> None:
        self._switch_page(0)
        self._analyze_bgr_async(bgr, "Camera Snapshot")

    def _analyze_bgr_async(self, bgr: np.ndarray, label: str) -> None:
        if self.pipeline is None:
            return
        self.current_bgr = bgr
        self.lbl_file_pill.setText(f"SCANNING: {label}...")
        worker = BgrScanWorker(self.pipeline, bgr, label)
        worker.signals.finished.connect(self._on_bgr_finished)
        worker.signals.failed.connect(lambda e: QMessageBox.critical(self, "Scan Failed", e))
        self.pool.start(worker)

    def _on_bgr_finished(self, bgr: np.ndarray, res: ImageAnalysisResult) -> None:
        self.current_bgr = bgr
        self._on_scan_finished(res)

    def analyze_file(self, path: str) -> None:
        if self.pipeline is None:
            QMessageBox.information(self, "Loading", "Forensic engine is initializing.")
            return
        self.lbl_file_pill.setText(f"SCANNING: {Path(path).name}...")
        raw_bytes = np.fromfile(path, dtype=np.uint8)
        self.current_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)

        worker = ImageScanWorker(self.pipeline, path, generate_xai=True)
        worker.signals.finished.connect(self._on_scan_finished)
        worker.signals.failed.connect(lambda e: QMessageBox.critical(self, "Scan Failed", e))
        self.pool.start(worker)

    def _on_scan_finished(self, result: ImageAnalysisResult) -> None:
        if result.error:
            QMessageBox.warning(self, "Image Error", result.error)
            self.lbl_file_pill.setText("ERROR")
            return

        self.current_result = result
        self.db.save_result(result)
        self.btn_pdf.setEnabled(True)
        self.btn_json.setEnabled(True)

        name = Path(result.source_path).name if result.source_path not in ("Clipboard", "Camera Snapshot") else result.source_path
        self.lbl_file_pill.setText(
            f"{name}  |  {result.image_width}x{result.image_height}  |  {result.inference_ms:.0f} ms"
        )

        if self.current_bgr is not None:
            self.canvas.set_analysis_result(self.current_bgr, result, is_bgr=True)

        self._rebuild_face_pills(result, result.primary_face_index)
        self._display_face_metrics(result, result.primary_face_index)

    def _rebuild_face_pills(self, result: ImageAnalysisResult, selected_idx: int) -> None:
        for p in self._face_pills:
            self.face_bar.removeWidget(p)
            p.deleteLater()
        self._face_pills.clear()

        real_faces = [f for f in result.faces if not f.is_full_frame_fallback]
        if not real_faces:
            self.lbl_face_count.setText("Full-frame forensic scan (0 isolated face boxes)")
            return

        self.lbl_face_count.setText(f"{len(real_faces)} TARGET{'S' if len(real_faces) > 1 else ''}:")
        for face in real_faces:
            pct = f"{face.human_percent:.0f}% H" if face.human_percent >= face.ai_percent else f"{face.ai_percent:.0f}% AI"
            pill = QPushButton(f" #{face.face_index + 1} • {pct}")
            pill.setObjectName("LensPill")
            pill.setCursor(Qt.PointingHandCursor)
            if face.crop_rgb is not None:
                pill.setIcon(_crop_to_icon(face.crop_rgb, 20))
                pill.setIconSize(QSize(20, 20))
            pill.setProperty("active", "true" if face.face_index == selected_idx else "false")
            pill.clicked.connect(lambda _, idx=face.face_index: self._select_face(idx))
            self._face_pills.append(pill)
            self.face_bar.insertWidget(self.face_bar.count() - 1, pill)

    def _select_face(self, face_idx: int) -> None:
        if not self.current_result or not self.current_result.faces:
            return
        self.canvas.set_selected_face(face_idx)
        for i, pill in enumerate(self._face_pills):
            pill.setProperty("active", "true" if i == face_idx else "false")
            pill.style().unpolish(pill)
            pill.style().polish(pill)
        self._display_face_metrics(self.current_result, face_idx)

    def _display_face_metrics(self, result: ImageAnalysisResult, face_idx: int) -> None:
        face: FaceAnalysis = result.faces[min(face_idx, len(result.faces) - 1)]

        self.hero_gauge.set_scores(
            face.ai_percent,
            face.human_percent,
            face.verdict_level,
            face.artificial_percent,
            face.deepfake_percent,
        )

        q = face.quality.overall_score
        q_col = "#00E676" if q >= 65 else ("#FFB300" if q >= 40 else "#FF2E54")
        self.mini_quality.set_value(q, q_col)

        spec_trust = round(max(0.0, 100.0 - face.frequency.spectral_anomaly_score), 1)
        s_col = "#00E676" if spec_trust >= 70 else ("#FFB300" if spec_trust >= 45 else "#FF2E54")
        self.mini_spectral.set_value(spec_trust, s_col)

        trust = round(0.55 * result.metadata.integrity_score + 0.45 * face.frequency.noise_consistency, 1)
        t_col = "#00E5FF" if trust >= 60 else ("#FFB300" if trust >= 38 else "#FF2E54")
        self.mini_integrity.set_value(trust, t_col)

        ai_tag = result.metadata.ai_software_detected or result.metadata.camera_info
        meta_line = f"PROVENANCE: {result.metadata.file_format} • {ai_tag}"
        self.radar_card.set_telemetry(face.radar_scores, face.generator_scores, meta_line)
        self.checks_card.set_checks(face.forensic_checks)

    def _export_pdf(self) -> None:
        if not self.current_result:
            return
        default_name = f"FaceTruth_{Path(self.current_result.source_path).stem}_Report.pdf"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save PDF Forensic Report", str(REPORTS_DIR / default_name), "PDF Files (*.pdf)"
        )
        if path:
            export_forensic_pdf(self.current_result, path)
            QMessageBox.information(self, "Report Saved", f"PDF saved to:\n{path}")

    def _export_json(self) -> None:
        if not self.current_result:
            return
        default_name = f"FaceTruth_{Path(self.current_result.source_path).stem}.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save JSON Report", str(REPORTS_DIR / default_name), "JSON Files (*.json)"
        )
        if not path:
            return
        payload = {
            "source_path": self.current_result.source_path,
            "resolution": [self.current_result.image_width, self.current_result.image_height],
            "inference_ms": self.current_result.inference_ms,
            "overall_ai_percent": self.current_result.overall_ai_percent,
            "overall_human_percent": self.current_result.overall_human_percent,
            "overall_verdict": self.current_result.overall_verdict,
            "faces": [
                {
                    "face_index": f.face_index,
                    "ai_percent": f.ai_percent,
                    "human_percent": f.human_percent,
                    "verdict": f.verdict,
                    "cf_score": f.cf_score,
                    "subtype_ai_score": f.subtype_ai_score,
                    "generator_scores": f.generator_scores,
                    "forensic_checks": [
                        {"check": c[0], "status": c[1], "detail": c[2]} for c in f.forensic_checks
                    ],
                }
                for f in self.current_result.faces
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        QMessageBox.information(self, "Exported", f"JSON saved to:\n{path}")

    def closeEvent(self, event) -> None:
        self.camera_page.stop_camera()
        self.pool.waitForDone(2000)
        super().closeEvent(event)
