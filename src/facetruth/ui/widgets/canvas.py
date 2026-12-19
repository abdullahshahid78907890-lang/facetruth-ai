"""Cyber Forensics Operations Viewport with biometric ray-mesh HUD, laser sweep, and lenses."""

import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import qtawesome as qta
from PyQt5.QtCore import QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt5.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from facetruth.core.models import FaceBox, ImageAnalysisResult


def _numpy_rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    rgb_c = np.ascontiguousarray(rgb)
    h, w, ch = rgb_c.shape
    qimg = QImage(rgb_c.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def _draw_biometric_scanner_hud(
    p: QPainter,
    box: FaceBox,
    ox: int,
    oy: int,
    sx: float,
    sy: float,
    color: QColor,
    scan_phase: float,
    is_selected: bool = True,
) -> Tuple[QRect, QPointF]:
    """
    Draws a sleek Cyber Office biometric facial scan HUD (NO square box):
    - Elliptical tactical radar ring + segmented orbital arcs + radiating ray ticks
    - Anatomical facial triangulation wireframe rays across eyes, nose, mouth, jaw, and forehead
    - Sweeping laser scan ray with gradient trail clipped to the facial ellipse
    """
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)

    fx = ox + box.x * sx
    fy = oy + box.y * sy
    fw = max(24.0, box.w * sx)
    fh = max(30.0, box.h * sy)
    cx = fx + fw * 0.5
    cy = fy + fh * 0.5

    # Oval bounding rect slightly padded around face contour
    rx = fw * 0.56
    ry = fh * 0.56
    oval_rect = QRectF(cx - rx, cy - ry, rx * 2.0, ry * 2.0)

    # 1. Outer segmented orbital arcs + radiating ray ticks (zero square rectangle!)
    arc_col = QColor(color)
    arc_col.setAlpha(215 if is_selected else 145)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(arc_col, 2.2 if is_selected else 1.5, Qt.SolidLine, Qt.RoundCap))
    for start_deg in (20, 110, 200, 290):
        p.drawArc(oval_rect, start_deg * 16, 50 * 16)

    # Thin inner dashed guide ring
    inner_oval = oval_rect.adjusted(5.0, 5.0, -5.0, -5.0)
    dash_col = QColor(color)
    dash_col.setAlpha(85 if is_selected else 50)
    p.setPen(QPen(dash_col, 1.0, Qt.DashLine))
    p.drawEllipse(inner_oval)

    # Radiating ray ticks around outer perimeter
    tick_col = QColor(color)
    tick_col.setAlpha(155 if is_selected else 90)
    p.setPen(QPen(tick_col, 1.2, Qt.SolidLine, Qt.RoundCap))
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        ray_len = 8.0 if deg % 45 == 0 else 4.0
        x1 = cx + (rx + 2.0) * math.cos(rad)
        y1 = cy + (ry + 2.0) * math.sin(rad)
        x2 = cx + (rx + 2.0 + ray_len) * math.cos(rad)
        y2 = cy + (ry + 2.0 + ray_len) * math.sin(rad)
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    # 2. Sweeping biometric laser scan ray clipped inside face oval
    if is_selected:
        p.save()
        clip_oval = QPainterPath()
        clip_oval.addEllipse(inner_oval)
        p.setClipPath(clip_oval)

        sweep_norm = 0.5 - 0.5 * math.cos(scan_phase * math.pi * 2.0)  # smooth 0..1..0
        laser_y = inner_oval.top() + sweep_norm * inner_oval.height()
        trail_h = max(18.0, fh * 0.22)

        grad = QLinearGradient(0, laser_y - trail_h, 0, laser_y + 2.0)
        c_clear = QColor(color)
        c_clear.setAlpha(0)
        c_glow = QColor(color)
        c_glow.setAlpha(75)
        grad.setColorAt(0.0, c_clear)
        grad.setColorAt(0.75, c_glow)
        grad.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 135))
        p.fillRect(QRectF(inner_oval.left(), laser_y - trail_h, inner_oval.width(), trail_h + 2.0), grad)

        laser_col = QColor(225, 252, 255) if color != QColor("#FF2E54") else QColor(255, 190, 205)
        p.setPen(QPen(laser_col, 1.8))
        p.drawLine(QPointF(inner_oval.left(), laser_y), QPointF(inner_oval.right(), laser_y))
        p.restore()

    # 3. Facial Biometric Triangulation Mesh & Landmark Rays
    mesh_col = QColor(0, 229, 255, 155 if is_selected else 95)
    core_ray_col = QColor(color.red(), color.green(), color.blue(), 195 if is_selected else 120)

    if len(box.landmarks) == 5:
        re = QPointF(ox + box.landmarks[0][0] * sx, oy + box.landmarks[0][1] * sy)
        le = QPointF(ox + box.landmarks[1][0] * sx, oy + box.landmarks[1][1] * sy)
        nose = QPointF(ox + box.landmarks[2][0] * sx, oy + box.landmarks[2][1] * sy)
        rm = QPointF(ox + box.landmarks[3][0] * sx, oy + box.landmarks[3][1] * sy)
        lm = QPointF(ox + box.landmarks[4][0] * sx, oy + box.landmarks[4][1] * sy)

        eye_mid = QPointF((re.x() + le.x()) * 0.5, (re.y() + le.y()) * 0.5)
        mouth_c = QPointF((rm.x() + lm.x()) * 0.5, (rm.y() + lm.y()) * 0.5)

        # Face axis basis for anatomical contour nodes
        dx = le.x() - re.x()
        dy = le.y() - re.y()
        eye_dist = max(8.0, math.hypot(dx, dy))
        ux, uy = dx / eye_dist, dy / eye_dist  # right->left axis
        vx, vy = -uy, ux  # downward face axis

        def pt(u_mul: float, v_mul: float, origin: QPointF = eye_mid) -> QPointF:
            return QPointF(
                origin.x() + u_mul * eye_dist * ux + v_mul * eye_dist * vx,
                origin.y() + u_mul * eye_dist * uy + v_mul * eye_dist * vy,
            )

        brow_c = pt(0.0, -0.22)
        forehead_c = pt(0.0, -0.82)
        forehead_r = pt(-0.62, -0.62)
        forehead_l = pt(0.62, -0.62)
        temple_r = pt(-0.98, -0.05)
        temple_l = pt(0.98, -0.05)
        cheek_r = pt(-0.76, 0.58)
        cheek_l = pt(0.76, 0.58)
        jaw_r = pt(-0.62, 1.15)
        jaw_l = pt(0.62, 1.15)
        chin = pt(0.0, 1.52)

        nodes = [
            forehead_c, forehead_r, forehead_l, brow_c,
            temple_r, temple_l, re, le, nose,
            cheek_r, cheek_l, rm, lm, mouth_c,
            jaw_r, jaw_l, chin,
        ]

        # Outer & inner triangulation mesh edges
        edges = [
            (forehead_c, forehead_r), (forehead_c, forehead_l), (forehead_c, brow_c),
            (forehead_r, brow_c), (forehead_l, brow_c),
            (forehead_r, temple_r), (forehead_l, temple_l),
            (temple_r, re), (temple_l, le),
            (forehead_r, re), (forehead_l, le),
            (brow_c, re), (brow_c, le), (brow_c, nose),
            (re, le), (re, nose), (le, nose),
            (temple_r, cheek_r), (temple_l, cheek_l),
            (re, cheek_r), (le, cheek_l),
            (cheek_r, nose), (cheek_l, nose),
            (cheek_r, rm), (cheek_l, lm),
            (nose, rm), (nose, lm), (nose, mouth_c),
            (rm, mouth_c), (lm, mouth_c),
            (cheek_r, jaw_r), (cheek_l, jaw_l),
            (rm, jaw_r), (lm, jaw_l),
            (jaw_r, chin), (jaw_l, chin), (mouth_c, chin),
            (rm, chin), (lm, chin),
        ]

        p.setPen(QPen(mesh_col, 1.0 if fw >= 70 else 0.8))
        for a, b in edges:
            p.drawLine(a, b)

        # Core biometric rays (eyes -> nose -> mouth) highlighted
        p.setPen(QPen(core_ray_col, 1.4))
        for a, b in ((re, nose), (le, nose), (re, le), (nose, mouth_c), (rm, lm)):
            p.drawLine(a, b)

        # Eye iris target rings (when face is large enough)
        if fw >= 70:
            iris_r = max(5.0, min(11.0, eye_dist * 0.16))
            p.setPen(QPen(QColor(0, 229, 255, 220), 1.3))
            p.setBrush(Qt.NoBrush)
            for eye_pt in (re, le):
                p.drawEllipse(eye_pt, iris_r, iris_r)
                p.drawLine(QPointF(eye_pt.x() - iris_r - 3, eye_pt.y()), QPointF(eye_pt.x() - iris_r + 2, eye_pt.y()))
                p.drawLine(QPointF(eye_pt.x() + iris_r - 2, eye_pt.y()), QPointF(eye_pt.x() + iris_r + 3, eye_pt.y()))

        # Glowing biometric mesh nodes
        p.setPen(Qt.NoPen)
        node_r = 2.1 if fw >= 85 else 1.5
        p.setBrush(QBrush(QColor(0, 229, 255, 225)))
        for n_pt in nodes:
            p.drawEllipse(n_pt, node_r, node_r)
        p.setBrush(QBrush(color))
        for key_pt in (re, le, nose, rm, lm):
            p.drawEllipse(key_pt, node_r + 0.6, node_r + 0.6)

    # Leader anchor point at top-right of oval for callout ray
    anchor = QPointF(cx + rx * 0.68, cy - ry * 0.72)
    p.restore()
    return oval_rect.toRect(), anchor


class InteractiveImageCanvas(QWidget):
    """SOC tactical viewport supporting Image Forensics and Live Surveillance biometric ray HUD."""

    file_dropped = pyqtSignal(str)
    upload_requested = pyqtSignal()
    paste_requested = pyqtSignal()
    face_selected = pyqtSignal(int)

    LENS_ORIGINAL = "original"
    LENS_HEATMAP = "heatmap"
    LENS_FFT = "fft"
    LENS_ELA = "ela"

    def __init__(self, placeholder_mode: str = "upload", parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(placeholder_mode == "upload")
        self.setMinimumSize(440, 420)
        self._placeholder_mode = placeholder_mode

        self._base_rgb: Optional[np.ndarray] = None
        self._result: Optional[ImageAnalysisResult] = None
        self._live_boxes: List[FaceBox] = []
        self._selected_face: int = 0
        self._lens_mode: str = self.LENS_ORIGINAL
        self._face_screen_rects: Dict[int, QRect] = {}
        self._scan_phase: float = 0.0

        # Smooth 30 FPS laser sweep timer (active only when faces are visible)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._advance_scan_animation)

        self._build_empty_state()

    def _advance_scan_animation(self) -> None:
        if self._base_rgb is None or self._lens_mode != self.LENS_ORIGINAL:
            self._anim_timer.stop()
            return
        self._scan_phase = (self._scan_phase + 0.016) % 1.0
        self.update()

    def _sync_anim_state(self) -> None:
        has_targets = self._base_rgb is not None and self._lens_mode == self.LENS_ORIGINAL and (
            bool(self._live_boxes)
            or bool(self._result and any(not f.is_full_frame_fallback for f in self._result.faces))
        )
        if has_targets:
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            self._anim_timer.stop()

    def _build_empty_state(self) -> None:
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)

        self._empty_box = QWidget()
        self._empty_box.setStyleSheet(
            "background-color: #070C16; border: 1px dashed #1F3554; border-radius: 14px;"
        )
        self._empty_box.setFixedSize(460, 265)
        eb = QVBoxLayout(self._empty_box)
        eb.setAlignment(Qt.AlignCenter)
        eb.setSpacing(10)

        icon_lbl = QLabel()
        icon_name = "fa5s.fingerprint" if self._placeholder_mode == "upload" else "fa5s.video"
        icon_lbl.setPixmap(qta.icon(icon_name, color="#00E5FF").pixmap(46, 46))
        icon_lbl.setAlignment(Qt.AlignCenter)
        icon_lbl.setStyleSheet("border: none; background: transparent;")

        title = QLabel(
            "DROP TARGET PORTRAIT FOR FORENSIC SCAN"
            if self._placeholder_mode == "upload"
            else "LIVE SURVEILLANCE FEED STANDBY"
        )
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 13.5px; font-weight: 800; color: #F8FAFC; letter-spacing: 0.9px; border: none; background: transparent;"
        )

        sub = QLabel(
            "PNG, JPG, WEBP, BMP, TIFF  •  Press Ctrl+V to paste clipboard evidence"
            if self._placeholder_mode == "upload"
            else "Click 'Start Feed' above to activate real-time biometric tracking"
        )
        sub.setAlignment(Qt.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet("font-size: 11px; color: #7C8BA1; border: none; background: transparent; padding: 0px 14px;")

        eb.addWidget(icon_lbl)
        eb.addWidget(title)
        eb.addWidget(sub)

        if self._placeholder_mode == "upload":
            btn = QPushButton("  Browse Evidence File")
            btn.setObjectName("CyberPrimary")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setIcon(qta.icon("fa5s.folder-open", color="white"))
            btn.clicked.connect(self.upload_requested.emit)
            eb.addSpacing(8)
            eb.addWidget(btn, alignment=Qt.AlignCenter)

        lay.addWidget(self._empty_box)

    def clear(self) -> None:
        self._base_rgb = None
        self._result = None
        self._live_boxes = []
        self._face_screen_rects.clear()
        self._empty_box.show()
        self._sync_anim_state()
        self.update()

    def set_lens_mode(self, mode: str) -> None:
        self._lens_mode = mode
        self._sync_anim_state()
        self.update()

    def set_selected_face(self, face_idx: int) -> None:
        self._selected_face = face_idx
        self.update()

    def set_analysis_result(self, bgr_or_rgb: np.ndarray, result: ImageAnalysisResult, is_bgr: bool = True) -> None:
        self._base_rgb = cv2.cvtColor(bgr_or_rgb, cv2.COLOR_BGR2RGB) if is_bgr else bgr_or_rgb.copy()
        self._result = result
        self._live_boxes = []
        self._selected_face = result.primary_face_index if result.faces else 0
        self._empty_box.hide()
        self._sync_anim_state()
        self.update()

    def set_live_frame(
        self,
        rgb_frame: np.ndarray,
        boxes: List[FaceBox],
        result: Optional[ImageAnalysisResult],
    ) -> None:
        self._base_rgb = rgb_frame
        self._live_boxes = boxes
        self._result = result
        self._empty_box.hide()
        self._sync_anim_state()
        self.update()

    def _active_display_rgb(self) -> Optional[np.ndarray]:
        if self._base_rgb is None:
            return None
        if not self._result or not self._result.faces:
            return self._base_rgb

        face = self._result.faces[min(self._selected_face, len(self._result.faces) - 1)]
        if self._lens_mode == self.LENS_HEATMAP and face.heatmap_rgb is not None:
            return face.heatmap_rgb
        if self._lens_mode == self.LENS_FFT and face.frequency.fft_preview is not None:
            return face.frequency.fft_preview
        if self._lens_mode == self.LENS_ELA and face.frequency.ela_preview is not None:
            return face.frequency.ela_preview
        return self._base_rgb

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        # Subtle SOC coordinate grid + ambient radial spotlight backdrop
        p.fillRect(self.rect(), QColor("#040810"))
        bg_rad = QRadialGradient(self.width() * 0.5, self.height() * 0.5, max(self.width(), self.height()) * 0.65)
        bg_rad.setColorAt(0.0, QColor(0, 120, 175, 22))
        bg_rad.setColorAt(1.0, QColor(4, 8, 16, 0))
        p.fillRect(self.rect(), bg_rad)

        p.setPen(QPen(QColor("#0B1424"), 1))
        for gx in range(0, self.width(), 28):
            p.drawLine(gx, 0, gx, self.height())
        for gy in range(0, self.height(), 28):
            p.drawLine(0, gy, self.width(), gy)

        disp = self._active_display_rgb()
        if disp is None:
            return

        pix = _numpy_rgb_to_qpixmap(disp)
        pad = 12
        avail_w = max(10, self.width() - pad * 2)
        avail_h = max(10, self.height() - pad * 2)
        scaled = pix.scaled(avail_w, avail_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        ox = (self.width() - scaled.width()) // 2
        oy = (self.height() - scaled.height()) // 2
        p.drawPixmap(ox, oy, scaled)

        self._face_screen_rects.clear()
        if self._lens_mode != self.LENS_ORIGINAL:
            return

        img_h, img_w = self._base_rgb.shape[:2]
        sx = scaled.width() / float(max(1, img_w))
        sy = scaled.height() / float(max(1, img_h))

        # Live Surveillance biometric ray HUD
        if self._live_boxes:
            lvl = self._result.overall_verdict_level if self._result else "uncertain"
            color = QColor("#00E676") if lvl == "human" else (QColor("#FF2E54") if lvl == "ai" else QColor("#00E5FF"))
            for i, box in enumerate(self._live_boxes):
                oval_rect, anchor = _draw_biometric_scanner_hud(
                    p, box, ox, oy, sx, sy, color, self._scan_phase, is_selected=(i == 0)
                )
                if self._result and i == 0:
                    tag = (
                        f"ID #{i + 1}  HUMAN {self._result.overall_human_percent:.0f}%  |  AI {self._result.overall_ai_percent:.0f}%"
                    )
                else:
                    tag = f"TARGET #{i + 1}"
                self._draw_callout_tag(p, anchor, oval_rect, oy, self.width() - 14, tag, color)
            return

        # Static Image Forensics biometric ray HUD
        if not self._result or not self._result.faces:
            return

        for face in self._result.faces:
            if face.is_full_frame_fallback:
                continue
            color = (
                QColor("#00E676")
                if face.verdict_level == "human"
                else (QColor("#FF2E54") if face.verdict_level == "ai" else QColor("#FFB300"))
            )
            is_sel = face.face_index == self._selected_face
            oval_rect, anchor = _draw_biometric_scanner_hud(
                p, face.box, ox, oy, sx, sy, color, self._scan_phase, is_selected=is_sel
            )
            self._face_screen_rects[face.face_index] = oval_rect

            tag = (
                f"#{face.face_index + 1}  "
                + (
                    f"HUMAN {face.human_percent:.1f}%"
                    if face.human_percent >= face.ai_percent
                    else f"AI SYNTHETIC {face.ai_percent:.1f}%"
                )
            )
            self._draw_callout_tag(p, anchor, oval_rect, oy, self.width() - 14, tag, color)

    @staticmethod
    def _draw_callout_tag(
        p: QPainter,
        anchor: QPointF,
        oval_rect: QRect,
        min_y: int,
        max_x: int,
        text: str,
        accent: QColor,
    ) -> None:
        """Draws a sleek tactical leader-ray callout pill above/beside the face oval."""
        p.save()
        p.setFont(QFont("Consolas", 9, QFont.Bold))
        tw = p.fontMetrics().horizontalAdvance(text) + 18
        th = 22

        tag_x = min(max_x - tw, max(12, int(anchor.x() + 12)))
        tag_y = max(min_y + 4, int(oval_rect.top() - 16))
        if tag_x + tw > max_x:
            tag_x = max(12, int(oval_rect.center().x() - tw / 2))

        # Diagonal cyber leader ray from oval edge to badge
        elbow = QPointF(tag_x - 6, tag_y + th * 0.5)
        if anchor.x() < tag_x:
            p.setPen(QPen(accent, 1.4))
            p.drawLine(anchor, elbow)
            p.drawLine(elbow, QPointF(tag_x, tag_y + th * 0.5))

        # Dark translucent pill with bright accent border
        p.setBrush(QColor(6, 11, 20, 228))
        p.setPen(QPen(accent, 1.4))
        p.drawRoundedRect(tag_x, tag_y, tw, th, 4, 4)

        p.setPen(accent)
        p.drawText(QRect(tag_x, tag_y, tw, th), Qt.AlignCenter, text)
        p.restore()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._result:
            pos = event.pos()
            for idx, rect in self._face_screen_rects.items():
                if rect.contains(pos):
                    self._selected_face = idx
                    self.face_selected.emit(idx)
                    self.update()
                    return

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path:
                self.file_dropped.emit(path)
