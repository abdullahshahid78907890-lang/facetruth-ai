"""Custom vector-rendered gauges, radar chart, and generator breakdown bars."""

import math
from typing import Dict, List
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class ArcGaugeWidget(QWidget):
    """Half-circle speedometer gauge for Quality or Spectral Integrity metrics."""

    def __init__(self, title: str, accent_hex: str = "#38BDF8", parent: QWidget = None) -> None:
        super().__init__(parent)
        self.title = title
        self.accent_color = QColor(accent_hex)
        self._value: float | None = None
        self._status_text = "None"
        self.setMinimumSize(145, 112)

    def set_value(self, value: float | None, status_text: str | None = None, color_hex: str | None = None) -> None:
        self._value = value
        self._status_text = status_text if status_text is not None else (f"{value:.0f}%" if value is not None else "None")
        if color_hex:
            self.accent_color = QColor(color_hex)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        size = min(w - 28, (h - 24) * 1.55)
        rect = QRectF((w - size) / 2.0, 14, size, size)

        # Track arc
        track_pen = QPen(QColor("#1F2937"), 10, Qt.SolidLine, Qt.RoundCap)
        p.setPen(track_pen)
        p.drawArc(rect, 0 * 16, 180 * 16)

        # Value arc
        if self._value is not None:
            pct = max(0.0, min(100.0, self._value)) / 100.0
            val_pen = QPen(self.accent_color, 10, Qt.SolidLine, Qt.RoundCap)
            p.setPen(val_pen)
            p.drawArc(rect, 180 * 16, int(-180 * 16 * pct))

        # Title
        p.setPen(QColor("#94A3B8"))
        p.setFont(QFont("Segoe UI", 9, QFont.DemiBold))
        p.drawText(QRectF(0, h - 42, w, 18), Qt.AlignCenter, self.title)

        # Status readout
        p.setPen(QColor("#F8FAFC") if self._value is not None else QColor("#64748B"))
        p.setFont(QFont("Segoe UI", 12, QFont.Bold))
        p.drawText(QRectF(0, h - 24, w, 22), Qt.AlignCenter, self._status_text)


class DualRingGaugeWidget(QWidget):
    """Signature circular ring gauge displaying AI % vs Human % simultaneously."""

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self._ai_pct: float | None = None
        self._human_pct: float | None = None
        self._verdict = "Ready"
        self._level = "idle"
        self.setMinimumSize(175, 175)

    def set_scores(self, ai_pct: float | None, human_pct: float | None, verdict: str, level: str) -> None:
        self._ai_pct = ai_pct
        self._human_pct = human_pct
        self._verdict = verdict
        self._level = level
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        ring_size = min(w, h) - 24
        rect = QRectF((w - ring_size) / 2.0, (h - ring_size) / 2.0, ring_size, ring_size)

        # Base ring
        p.setPen(QPen(QColor("#1F2937"), 14, Qt.SolidLine, Qt.FlatCap))
        p.drawArc(rect, 0, 360 * 16)

        if self._ai_pct is not None and self._human_pct is not None:
            # Draw Human arc (emerald) and AI arc (crimson/amber)
            ai_span = int(360 * 16 * (self._ai_pct / 100.0))
            human_span = 360 * 16 - ai_span

            if human_span > 0:
                p.setPen(QPen(QColor("#22C55E"), 14, Qt.SolidLine, Qt.FlatCap))
                p.drawArc(rect, 90 * 16, human_span)

            ai_color = QColor("#EF4444") if self._level == "ai" else (
                QColor("#F59E0B") if self._level == "uncertain" else QColor("#EF4444")
            )
            if ai_span > 0:
                p.setPen(QPen(ai_color, 14, Qt.SolidLine, Qt.FlatCap))
                p.drawArc(rect, 90 * 16, -ai_span)

            # Center primary value
            dominant_is_ai = self._ai_pct >= self._human_pct
            main_label = "AI FACE" if dominant_is_ai else "HUMAN"
            main_val = self._ai_pct if dominant_is_ai else self._human_pct
            main_color = QColor("#F87171") if self._level == "ai" else (
                QColor("#FBBF24") if self._level == "uncertain" else QColor("#4ADE80")
            )

            p.setPen(main_color)
            p.setFont(QFont("Segoe UI", 9, QFont.Bold))
            p.drawText(QRectF(0, h / 2 - 34, w, 18), Qt.AlignCenter, main_label)

            p.setPen(QColor("#F8FAFC"))
            p.setFont(QFont("Segoe UI", 20, QFont.Bold))
            p.drawText(QRectF(0, h / 2 - 14, w, 30), Qt.AlignCenter, f"{main_val:.1f}%")

            p.setPen(QColor("#94A3B8"))
            p.setFont(QFont("Segoe UI", 8, QFont.DemiBold))
            p.drawText(
                QRectF(0, h / 2 + 18, w, 18),
                Qt.AlignCenter,
                f"AI {self._ai_pct:.1f}%  |  Human {self._human_pct:.1f}%",
            )
        else:
            p.setPen(QColor("#94A3B8"))
            p.setFont(QFont("Segoe UI", 11, QFont.Bold))
            p.drawText(QRectF(0, h / 2 - 20, w, 20), Qt.AlignCenter, "AI / HUMAN")
            p.setPen(QColor("#64748B"))
            p.setFont(QFont("Segoe UI", 12, QFont.Bold))
            p.drawText(QRectF(0, h / 2 + 2, w, 22), Qt.AlignCenter, "None")


class RadarChartWidget(QWidget):
    """5-axis forensic radar/spider chart."""

    DEFAULT_AXES = ["Neural AI", "Deepfake", "Spectral", "ELA Anomaly", "Skin Smooth"]

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self._scores: Dict[str, float] = {k: 0.0 for k in self.DEFAULT_AXES}
        self._has_data = False
        self.setMinimumSize(185, 175)

    def set_scores(self, scores: Dict[str, float] | None) -> None:
        if not scores:
            self._scores = {k: 0.0 for k in self.DEFAULT_AXES}
            self._has_data = False
        else:
            self._scores = scores
            self._has_data = True
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0 + 4
        radius = min(w, h) * 0.32
        axes = list(self._scores.keys())
        n = len(axes)
        if n < 3:
            return

        # Concentric grid polygons
        p.setPen(QPen(QColor("#243044"), 1))
        for ring in (0.25, 0.5, 0.75, 1.0):
            poly = QPolygonF()
            for i in range(n):
                ang = -math.pi / 2 + (2 * math.pi * i / n)
                poly.append(QPointF(cx + radius * ring * math.cos(ang), cy + radius * ring * math.sin(ang)))
            p.drawPolygon(poly)

        # Spokes + labels
        p.setFont(QFont("Segoe UI", 8))
        for i, label in enumerate(axes):
            ang = -math.pi / 2 + (2 * math.pi * i / n)
            ex = cx + radius * math.cos(ang)
            ey = cy + radius * math.sin(ang)
            p.setPen(QPen(QColor("#243044"), 1))
            p.drawLine(QPointF(cx, cy), QPointF(ex, ey))

            lx = cx + (radius + 22) * math.cos(ang)
            ly = cy + (radius + 16) * math.sin(ang)
            p.setPen(QColor("#94A3B8"))
            p.drawText(QRectF(lx - 38, ly - 9, 76, 18), Qt.AlignCenter, label)

        # Data polygon
        if self._has_data:
            data_poly = QPolygonF()
            for i, label in enumerate(axes):
                val = max(0.0, min(100.0, self._scores[label])) / 100.0
                ang = -math.pi / 2 + (2 * math.pi * i / n)
                data_poly.append(QPointF(cx + radius * val * math.cos(ang), cy + radius * val * math.sin(ang)))

            path = QPainterPath()
            path.addPolygon(data_poly)
            p.fillPath(path, QColor(56, 189, 248, 70))
            p.setPen(QPen(QColor("#38BDF8"), 2))
            p.drawPolygon(data_poly)


class ClassBarsWidget(QFrame):
    """Generator / Class likelihood breakdown panel matching the blueprint."""

    PALETTE = {
        "Human Made (Real)": "#22C55E",
        "Diffusion (SD / Flux / DALL-E)": "#3B82F6",
        "Midjourney / Photoreal AI": "#C084FC",
        "Deepfake / Face-Swap": "#EF4444",
        "GAN (StyleGAN)": "#FACC15",
    }

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(14, 12, 14, 12)
        self._layout.setSpacing(8)

        header = QHBoxLayout()
        lbl_left = QLabel("Class / Generator")
        lbl_left.setObjectName("SectionTitle")
        lbl_right = QLabel("Likelihood")
        lbl_right.setObjectName("SubtitleLabel")
        header.addWidget(lbl_left)
        header.addStretch()
        header.addWidget(lbl_right)
        self._layout.addLayout(header)

        self._rows: Dict[str, tuple[QLabel, QWidget]] = {}
        for name, color in self.PALETTE.items():
            row_w = QWidget()
            row_l = QVBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(3)

            top = QHBoxLayout()
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {color}; font-size: 11px;")
            lbl = QLabel(name)
            lbl.setStyleSheet("color: #CBD5E1; font-size: 12px;")
            pct_lbl = QLabel("—")
            pct_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")
            top.addWidget(dot)
            top.addWidget(lbl)
            top.addStretch()
            top.addWidget(pct_lbl)

            bar_bg = QFrame()
            bar_bg.setFixedHeight(6)
            bar_bg.setStyleSheet("background-color: #1F2937; border-radius: 3px;")
            bar_fill = QFrame(bar_bg)
            bar_fill.setFixedHeight(6)
            bar_fill.setFixedWidth(0)
            bar_fill.setStyleSheet(f"background-color: {color}; border-radius: 3px;")

            row_l.addLayout(top)
            row_l.addWidget(bar_bg)
            self._layout.addWidget(row_w)
            self._rows[name] = (pct_lbl, (bar_bg, bar_fill))

    def set_scores(self, scores: Dict[str, float] | None) -> None:
        for name, (pct_lbl, (bar_bg, bar_fill)) in self._rows.items():
            if not scores or name not in scores:
                pct_lbl.setText("—")
                bar_fill.setFixedWidth(0)
                continue
            val = max(0.0, min(100.0, scores[name]))
            pct_lbl.setText(f"{val:.1f}%")
            total_w = max(120, bar_bg.width())
            bar_fill.setFixedWidth(int(total_w * (val / 100.0)))
