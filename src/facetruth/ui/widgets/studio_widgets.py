"""Modern Dribbble-style forensic dashboard cards, split bar, thumbnails, and live sparkline."""

from collections import deque
from typing import Dict, List, Optional
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from facetruth.core.models import FaceAnalysis, ImageAnalysisResult


def _rgb_to_pixmap(rgb: np.ndarray, size: int = 48) -> QPixmap:
    rgb_c = np.ascontiguousarray(rgb)
    h, w, ch = rgb_c.shape
    qimg = QImage(rgb_c.data, w, h, ch * w, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg.copy())
    return pix.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)


class SplitRatioBar(QWidget):
    """Sleek horizontal Human vs AI dual-color proportion bar."""

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self._human_pct = 50.0
        self._ai_pct = 50.0
        self._active = False
        self.setFixedHeight(12)

    def set_values(self, human_pct: float | None, ai_pct: float | None) -> None:
        if human_pct is None or ai_pct is None:
            self._active = False
        else:
            self._human_pct = max(0.0, min(100.0, human_pct))
            self._ai_pct = max(0.0, min(100.0, ai_pct))
            self._active = True
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        bg = QPainterPath()
        bg.addRoundedRect(QRectF(0, 0, w, h), h / 2.0, h / 2.0)
        p.fillPath(bg, QColor("#1E2638"))

        if not self._active:
            return

        p.setClipPath(bg)
        human_w = w * (self._human_pct / 100.0)
        if human_w > 0:
            p.fillRect(QRectF(0, 0, human_w, h), QColor("#10B981"))
        if human_w < w:
            p.fillRect(QRectF(human_w, 0, w - human_w, h), QColor("#F43F5E"))


class VerdictHeroCard(QFrame):
    """Clean top-level Verdict card showing Real Human vs AI Generated % clearly."""

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        top = QHBoxLayout()
        lbl_hdr = QLabel("Authenticity Verdict")
        lbl_hdr.setObjectName("CardTitle")
        self.badge = QLabel("READY")
        self.badge.setStyleSheet(
            "background-color: #1E293B; color: #94A3B8; padding: 4px 10px; "
            "border-radius: 6px; font-size: 11px; font-weight: 700;"
        )
        top.addWidget(lbl_hdr)
        top.addStretch()
        top.addWidget(self.badge)
        root.addLayout(top)

        # Main hero percentage row
        hero = QHBoxLayout()
        hero.setSpacing(10)
        self.lbl_main_pct = QLabel("—")
        self.lbl_main_pct.setStyleSheet("font-size: 32px; font-weight: 800; color: #F9FAFB;")
        self.lbl_main_desc = QLabel("Upload a photo or start live camera")
        self.lbl_main_desc.setObjectName("Muted")
        self.lbl_main_desc.setWordWrap(True)
        hero.addWidget(self.lbl_main_pct)
        hero.addWidget(self.lbl_main_desc, 1)
        root.addLayout(hero)

        self.split_bar = SplitRatioBar()
        root.addWidget(self.split_bar)

        # Dual numeric footer: Human % vs AI %
        foot = QHBoxLayout()
        self.lbl_human_val = QLabel("Human: —")
        self.lbl_human_val.setStyleSheet("color: #34D399; font-weight: 700; font-size: 12px;")
        self.lbl_ai_val = QLabel("AI Synthetic: —")
        self.lbl_ai_val.setStyleSheet("color: #FB7185; font-weight: 700; font-size: 12px;")
        foot.addWidget(self.lbl_human_val)
        foot.addStretch()
        foot.addWidget(self.lbl_ai_val)
        root.addLayout(foot)

    def reset(self) -> None:
        self.badge.setText("READY")
        self.badge.setStyleSheet(
            "background-color: #1E293B; color: #94A3B8; padding: 4px 10px; "
            "border-radius: 6px; font-size: 11px; font-weight: 700;"
        )
        self.lbl_main_pct.setText("—")
        self.lbl_main_desc.setText("Upload a photo or start live camera")
        self.lbl_human_val.setText("Human: —")
        self.lbl_ai_val.setText("AI Synthetic: —")
        self.split_bar.set_values(None, None)

    def set_result(self, ai_pct: float, human_pct: float, verdict: str, level: str, subtext: str = "") -> None:
        if level == "human":
            bg, fg = "#064E3B", "#34D399"
            tag = "REAL HUMAN"
            dom_pct = f"{human_pct:.1f}%"
            desc = subtext or "Authentic human facial features detected"
        elif level == "ai":
            bg, fg = "#4C0519", "#FB7185"
            tag = "AI GENERATED"
            dom_pct = f"{ai_pct:.1f}%"
            desc = subtext or "Synthetic / AI-generated facial patterns detected"
        else:
            bg, fg = "#451A03", "#FBBF24"
            tag = "INCONCLUSIVE"
            dom_pct = f"{max(ai_pct, human_pct):.1f}%"
            desc = subtext or "Heavy editing, filter, or mixed forensic signals"

        self.badge.setText(tag)
        self.badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; padding: 4px 10px; "
            "border-radius: 6px; font-size: 11px; font-weight: 700;"
        )
        self.lbl_main_pct.setText(dom_pct)
        self.lbl_main_desc.setText(desc)
        self.lbl_human_val.setText(f"Human: {human_pct:.1f}%")
        self.lbl_ai_val.setText(f"AI Synthetic: {ai_pct:.1f}%")
        self.split_bar.set_values(human_pct, ai_pct)


class _MetricRow(QWidget):
    """Single clean metric bar row."""

    def __init__(self, label: str, color_hex: str, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.color_hex = color_hex
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        top = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {color_hex}; font-size: 10px;")
        self.lbl_name = QLabel(label)
        self.lbl_name.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        self.lbl_val = QLabel("—")
        self.lbl_val.setStyleSheet("color: #F3F4F6; font-size: 12px; font-weight: 700;")
        top.addWidget(dot)
        top.addWidget(self.lbl_name)
        top.addStretch()
        top.addWidget(self.lbl_val)

        self.track = QFrame()
        self.track.setFixedHeight(6)
        self.track.setStyleSheet("background-color: #1B2333; border-radius: 3px;")
        self.fill = QFrame(self.track)
        self.fill.setFixedHeight(6)
        self.fill.setFixedWidth(0)
        self.fill.setStyleSheet(f"background-color: {color_hex}; border-radius: 3px;")

        lay.addLayout(top)
        lay.addWidget(self.track)
        self._last_pct = 0.0

    def set_value(self, value: float | None, suffix: str = "%") -> None:
        if value is None:
            self.lbl_val.setText("—")
            self._last_pct = 0.0
            self.fill.setFixedWidth(0)
            return
        pct = max(0.0, min(100.0, value))
        self._last_pct = pct
        self.lbl_val.setText(f"{pct:.1f}{suffix}")
        w = max(140, self.track.width())
        self.fill.setFixedWidth(int(w * (pct / 100.0)))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._last_pct > 0:
            self.fill.setFixedWidth(int(self.track.width() * (self._last_pct / 100.0)))


class SignalMetricsCard(QFrame):
    """Multi-signal forensic telemetry bars."""

    def __init__(self, title: str, items: List[tuple[str, str]], parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr = QLabel(title)
        hdr.setObjectName("CardTitle")
        lay.addWidget(hdr)

        self.rows: Dict[str, _MetricRow] = {}
        for name, color in items:
            row = _MetricRow(name, color)
            self.rows[name] = row
            lay.addWidget(row)

    def set_values(self, values: Dict[str, float] | None, suffix: str = "%") -> None:
        for name, row in self.rows.items():
            if not values or name not in values:
                row.set_value(None)
            else:
                row.set_value(values[name], suffix=suffix)


class FaceThumbnailStrip(QFrame):
    """Horizontal strip of detected face crops with clickable selection."""

    face_clicked = pyqtSignal(int)

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(10, 8, 10, 8)
        self._layout.setSpacing(8)

        self._info = QLabel("No faces scanned yet")
        self._info.setObjectName("Muted")
        self._layout.addWidget(self._info)
        self._layout.addStretch()
        self._cards: List[QPushButton] = []

    def update_faces(self, result: Optional[ImageAnalysisResult], selected_idx: int = 0) -> None:
        for c in self._cards:
            self._layout.removeWidget(c)
            c.deleteLater()
        self._cards.clear()

        if result is None or not result.faces:
            self._info.setText("No faces scanned yet")
            self._info.show()
            return

        real_faces = [f for f in result.faces if not f.is_full_frame_fallback]
        if not real_faces:
            self._info.setText("Full image analyzed (0 isolated face boxes)")
            self._info.show()
            return

        self._info.setText(f"{len(real_faces)} face{'s' if len(real_faces) > 1 else ''} detected:")
        self._info.show()

        for face in real_faces:
            btn = QPushButton()
            btn.setCursor(Qt.PointingHandCursor)
            btn.setCheckable(True)
            btn.setChecked(face.face_index == selected_idx)
            dominant = f"{face.human_percent:.0f}% Human" if face.human_percent >= face.ai_percent else f"{face.ai_percent:.0f}% AI"
            btn.setText(f"#{face.face_index + 1}  {dominant}")

            if face.crop_rgb is not None:
                from PyQt5.QtGui import QIcon
                btn.setIcon(QIcon(_rgb_to_pixmap(face.crop_rgb, 36)))
                btn.setIconSize(btn.iconSize() * 1.4 if not btn.iconSize().isEmpty() else btn.sizeHint())

            border = "#3B82F6" if face.face_index == selected_idx else "#243044"
            dot_bg = "#064E3B" if face.verdict_level == "human" else ("#4C0519" if face.verdict_level == "ai" else "#451A03")
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {dot_bg}; border: 2px solid {border}; "
                "border-radius: 8px; padding: 5px 10px; color: #F9FAFB; font-size: 12px; font-weight: 700; }}"
            )
            btn.clicked.connect(lambda _, idx=face.face_index: self.face_clicked.emit(idx))
            self._cards.append(btn)
            self._layout.insertWidget(self._layout.count() - 1, btn)


class LiveSparklineWidget(QFrame):
    """Real-time scrolling confidence sparkline for Live Camera Studio."""

    def __init__(self, max_points: int = 80, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(135)
        self._history: deque[float] = deque(maxlen=max_points)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        hdr = QHBoxLayout()
        t = QLabel("Live Human Confidence Timeline")
        t.setObjectName("CardTitle")
        self.lbl_cur = QLabel("Waiting...")
        self.lbl_cur.setObjectName("Muted")
        hdr.addWidget(t)
        hdr.addStretch()
        hdr.addWidget(self.lbl_cur)
        lay.addLayout(hdr)
        lay.addStretch()

    def push_human_score(self, human_pct: float) -> None:
        self._history.append(max(0.0, min(100.0, human_pct)))
        self.lbl_cur.setText(f"{human_pct:.1f}% Human")
        self.update()

    def clear(self) -> None:
        self._history.clear()
        self.lbl_cur.setText("Waiting...")
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(16, 40, max(20, self.width() - 32), max(20, self.height() - 52))
        # Midline (50%)
        p.setPen(QPen(QColor("#232C3F"), 1, Qt.DashLine))
        mid_y = rect.top() + rect.height() / 2.0
        p.drawLine(QPointF(rect.left(), mid_y), QPointF(rect.right(), mid_y))

        if len(self._history) < 2:
            return

        pts = list(self._history)
        step_x = rect.width() / max(1, len(pts) - 1)
        path = QPainterPath()
        for i, val in enumerate(pts):
            x = rect.left() + i * step_x
            y = rect.bottom() - (val / 100.0) * rect.height()
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)

        last_val = pts[-1]
        line_color = QColor("#10B981") if last_val >= 62 else (QColor("#F43F5E") if last_val <= 38 else QColor("#F59E0B"))
        p.setPen(QPen(line_color, 2.5))
        p.drawPath(path)
