"""Cyber Security Operations Center (SOC) gauges, radar telemetry, and artifact check widgets."""

import math
from collections import deque
from typing import Dict, List, Tuple
import qtawesome as qta
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class CyberHeroGauge(QFrame):
    """Primary SOC Threat & Authenticity Meter displaying AI % vs Human %."""

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("CyberCard")
        self.setMinimumHeight(204)
        self._ai_pct: float | None = None
        self._human_pct: float | None = None
        self._art_pct: float = 0.0
        self._df_pct: float = 0.0
        self._level = "idle"

    def reset(self) -> None:
        self._ai_pct = None
        self._human_pct = None
        self._art_pct = 0.0
        self._df_pct = 0.0
        self._level = "idle"
        self.update()

    def set_scores(
        self,
        ai_pct: float,
        human_pct: float,
        level: str,
        art_pct: float = 0.0,
        df_pct: float = 0.0,
    ) -> None:
        self._ai_pct = max(0.0, min(100.0, ai_pct))
        self._human_pct = max(0.0, min(100.0, human_pct))
        self._art_pct = max(0.0, min(100.0, art_pct))
        self._df_pct = max(0.0, min(100.0, df_pct))
        self._level = level
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()

        # Top header bar inside card
        p.setPen(QColor("#64748B"))
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(QRectF(14, 10, w - 148, 18), Qt.AlignLeft | Qt.AlignVCenter, "THREAT VERDICT")

        if self._ai_pct is None:
            pill_txt, pill_bg, pill_fg = "STANDBY", QColor("#10192A"), QColor("#64748B")
        elif self._level == "human":
            pill_txt, pill_bg, pill_fg = "VERIFIED HUMAN", QColor("#052B20"), QColor("#00E676")
        elif self._level == "ai":
            pill_txt, pill_bg, pill_fg = "AI SYNTHETIC", QColor("#360916"), QColor("#FF2E54")
        else:
            pill_txt, pill_bg, pill_fg = "INCONCLUSIVE", QColor("#332204"), QColor("#FFB300")

        p.setBrush(pill_bg)
        p.setPen(QPen(pill_fg, 1.1))
        pill_rect = QRectF(w - 130, 8, 116, 22)
        p.drawRoundedRect(pill_rect, 5, 5)
        p.setPen(pill_fg)
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(pill_rect, Qt.AlignCenter, pill_txt)

        # Dual-ring gauge centered
        ring_d = min(w - 64, h - 72)
        ring_rect = QRectF((w - ring_d) / 2.0, 34, ring_d, ring_d)
        cx, cy = ring_rect.center().x(), ring_rect.center().y()

        # Subtle ambient radial glow matching verdict
        from PyQt5.QtGui import QRadialGradient
        glow_col = QColor("#00E5FF") if self._ai_pct is None else (
            QColor("#00E676") if self._level == "human" else (QColor("#FF2E54") if self._level == "ai" else QColor("#FFB300"))
        )
        rad_g = QRadialGradient(QPointF(cx, cy), ring_d * 0.65)
        gc0 = QColor(glow_col)
        gc0.setAlpha(30 if self._ai_pct is not None else 12)
        gc1 = QColor(glow_col)
        gc1.setAlpha(0)
        rad_g.setColorAt(0.0, gc0)
        rad_g.setColorAt(1.0, gc1)
        p.setPen(Qt.NoPen)
        p.setBrush(rad_g)
        p.drawEllipse(QPointF(cx, cy), ring_d * 0.65, ring_d * 0.65)
        p.setBrush(Qt.NoBrush)

        # Subtle tactical tick perimeter
        outer_r = ring_d / 2.0 + 7
        p.setPen(QPen(QColor("#17263D"), 1))
        for deg in range(0, 360, 12):
            rad = math.radians(deg)
            p1 = QPointF(cx + (outer_r - 3) * math.cos(rad), cy + (outer_r - 3) * math.sin(rad))
            p2 = QPointF(cx + outer_r * math.cos(rad), cy + outer_r * math.sin(rad))
            p.drawLine(p1, p2)

        # Base dark track
        p.setPen(QPen(QColor("#141F33"), 11, Qt.SolidLine, Qt.FlatCap))
        p.drawArc(ring_rect, 0, 360 * 16)

        if self._ai_pct is not None and self._human_pct is not None:
            ai_span = int(360 * 16 * (self._ai_pct / 100.0))
            human_span = 360 * 16 - ai_span

            if human_span > 0:
                p.setPen(QPen(QColor("#00E676"), 11, Qt.SolidLine, Qt.FlatCap))
                p.drawArc(ring_rect, 90 * 16, human_span)
            if ai_span > 0:
                p.setPen(QPen(QColor("#FF2E54"), 11, Qt.SolidLine, Qt.FlatCap))
                p.drawArc(ring_rect, 90 * 16, -ai_span)

            dom_is_ai = self._ai_pct >= self._human_pct
            main_val = self._ai_pct if dom_is_ai else self._human_pct
            main_lbl = "AI RISK" if dom_is_ai else "HUMAN AUTH"
            main_col = QColor("#FF2E54") if dom_is_ai else QColor("#00E676")

            p.setPen(main_col)
            p.setFont(QFont("Segoe UI", 8, QFont.Bold))
            p.drawText(QRectF(0, cy - 30, w, 16), Qt.AlignCenter, main_lbl)

            p.setPen(QColor("#F8FAFC"))
            p.setFont(QFont("Consolas", 20, QFont.Bold))
            p.drawText(QRectF(0, cy - 12, w, 30), Qt.AlignCenter, f"{main_val:.1f}%")

            if self._art_pct > 0 or self._df_pct > 0:
                p.setPen(QColor("#7C8BA1"))
                p.setFont(QFont("Consolas", 8))
                p.drawText(
                    QRectF(0, cy + 19, w, 14),
                    Qt.AlignCenter,
                    f"GEN {self._art_pct:.0f}% | DF {self._df_pct:.0f}%",
                )

            # Bottom compact split readout
            p.setFont(QFont("Consolas", 9, QFont.Bold))
            p.setPen(QColor("#00E676"))
            p.drawText(
                QRectF(14, h - 24, w / 2 - 14, 18),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"HUMAN {self._human_pct:.1f}%",
            )
            p.setPen(QColor("#FF2E54"))
            p.drawText(
                QRectF(w / 2, h - 24, w / 2 - 14, 18),
                Qt.AlignRight | Qt.AlignVCenter,
                f"AI {self._ai_pct:.1f}%",
            )
        else:
            p.setPen(QColor("#475569"))
            p.setFont(QFont("Consolas", 10, QFont.Bold))
            p.drawText(ring_rect, Qt.AlignCenter, "STANDBY")


class MiniCircleGauge(QFrame):
    """Compact SOC donut telemetry card (Quality / Spectral Trust / Provenance)."""

    def __init__(self, title: str, accent_hex: str = "#00E5FF", parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("CyberCard")
        self.setMinimumHeight(98)
        self.title = title
        self.accent = QColor(accent_hex)
        self._val: float | None = None

    def set_value(self, value: float | None, accent_hex: str | None = None) -> None:
        self._val = None if value is None else max(0.0, min(100.0, value))
        if accent_hex:
            self.accent = QColor(accent_hex)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        p.setPen(QColor("#64748B"))
        p.setFont(QFont("Segoe UI", 7, QFont.Bold))
        p.drawText(QRectF(4, 7, w - 8, 14), Qt.AlignCenter, self.title.upper())

        d = min(w - 36, h - 34)
        rect = QRectF((w - d) / 2.0, 25, d, d)
        p.setPen(QPen(QColor("#141F33"), 6, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 0, 360 * 16)

        if self._val is not None:
            span = int(-360 * 16 * (self._val / 100.0))
            p.setPen(QPen(self.accent, 6, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 90 * 16, span)
            p.setPen(QColor("#F8FAFC"))
            p.setFont(QFont("Consolas", 11, QFont.Bold))
            p.drawText(rect, Qt.AlignCenter, f"{self._val:.0f}%")
        else:
            p.setPen(QColor("#475569"))
            p.setFont(QFont("Consolas", 10, QFont.Bold))
            p.drawText(rect, Qt.AlignCenter, "--")


class _RadarPlotWidget(QWidget):
    """Dedicated transparent radar spider canvas so it always paints cleanly over CyberCard."""

    AXES = ["AI Core", "Deepfake", "Spectral", "ELA", "Skin"]

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        self.setMinimumWidth(160)
        self.radar_vals = [0.0] * 5
        self.has_data = False

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0 + 2
        radius = min(w, h) * 0.29
        n = 5
        if radius < 18:
            return

        p.setPen(QPen(QColor("#1B2D47"), 1))
        for ring in (0.33, 0.66, 1.0):
            poly = QPolygonF()
            for i in range(n):
                ang = -math.pi / 2 + 2 * math.pi * i / n
                poly.append(QPointF(cx + radius * ring * math.cos(ang), cy + radius * ring * math.sin(ang)))
            p.drawPolygon(poly)

        p.setFont(QFont("Segoe UI", 7, QFont.Bold))
        for i, lbl in enumerate(self.AXES):
            ang = -math.pi / 2 + 2 * math.pi * i / n
            p.setPen(QPen(QColor("#1B2D47"), 1))
            p.drawLine(QPointF(cx, cy), QPointF(cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
            lx = cx + (radius + 19) * math.cos(ang)
            ly = cy + (radius + 13) * math.sin(ang)
            p.setPen(QColor("#8494AA"))
            p.drawText(QRectF(lx - 32, ly - 8, 64, 16), Qt.AlignCenter, lbl)

        if self.has_data:
            poly = QPolygonF()
            for i, val in enumerate(self.radar_vals):
                v = max(0.06, min(1.0, val / 100.0))
                ang = -math.pi / 2 + 2 * math.pi * i / n
                poly.append(QPointF(cx + radius * v * math.cos(ang), cy + radius * v * math.sin(ang)))
            path = QPainterPath()
            path.addPolygon(poly)
            p.fillPath(path, QColor(0, 229, 255, 62))
            p.setPen(QPen(QColor("#00E5FF"), 2))
            p.drawPolygon(poly)


class CyberRadarCard(QFrame):
    """5-axis SOC forensic radar chart + class attribution matrix."""

    AXES = ["AI Core", "Deepfake", "Spectral", "ELA", "Skin"]

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("CyberCard")
        self.setMinimumHeight(175)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 10, 12, 10)
        lay.setSpacing(10)

        self._radar_area = _RadarPlotWidget()
        lay.addWidget(self._radar_area, 5)

        right_col = QVBoxLayout()
        right_col.setSpacing(6)
        hdr = QLabel("ATTRIBUTION MATRIX")
        hdr.setObjectName("SectionHdr")
        right_col.addWidget(hdr)

        self._rows: Dict[str, Tuple[QLabel, QFrame, QFrame, str]] = {}
        specs = [
            ("Human Real", "#00E676"),
            ("Gen AI", "#00E5FF"),
            ("Deepfake", "#FF2E54"),
            ("GAN", "#FFB300"),
        ]
        for label, col in specs:
            row_w = QWidget()
            row_w.setStyleSheet("background: transparent;")
            row_l = QVBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(2)

            top = QHBoxLayout()
            name_l = QLabel(label)
            name_l.setStyleSheet("color: #94A3B8; font-size: 10.5px; font-weight: 700;")
            val_l = QLabel("--")
            val_l.setStyleSheet(f"color: {col}; font-family: 'Consolas'; font-size: 11px; font-weight: 700;")
            top.addWidget(name_l)
            top.addStretch()
            top.addWidget(val_l)

            bg = QFrame()
            bg.setFixedHeight(4)
            bg.setStyleSheet("background-color: #131E30; border-radius: 2px;")
            fill = QFrame(bg)
            fill.setFixedHeight(4)
            fill.setFixedWidth(0)
            fill.setStyleSheet(f"background-color: {col}; border-radius: 2px;")

            row_l.addLayout(top)
            row_l.addWidget(bg)
            right_col.addWidget(row_w)
            self._rows[label] = (val_l, bg, fill, col)

        right_col.addStretch()
        self.lbl_meta_short = QLabel("PROVENANCE: --")
        self.lbl_meta_short.setObjectName("Muted")
        self.lbl_meta_short.setWordWrap(True)
        right_col.addWidget(self.lbl_meta_short)

        lay.addLayout(right_col, 6)

    def reset(self) -> None:
        self._radar_area.radar_vals = [0.0] * 5
        self._radar_area.has_data = False
        self._radar_area.update()
        for lbl, _, fill, _ in self._rows.values():
            lbl.setText("--")
            fill.setFixedWidth(0)
        self.lbl_meta_short.setText("PROVENANCE: --")
        self.update()

    def set_telemetry(
        self,
        radar: Dict[str, float],
        gen_scores: Dict[str, float],
        meta_line: str,
    ) -> None:
        self._radar_area.radar_vals = [
            radar.get("Neural AI", 0.0),
            radar.get("Deepfake", 0.0),
            radar.get("Spectral", 0.0),
            radar.get("ELA Anomaly", 0.0),
            radar.get("Skin Smooth", 0.0),
        ]
        self._radar_area.has_data = True
        self._radar_area.update()

        human_v = gen_scores.get("Human Made (Real)", 0.0)
        gen_v = gen_scores.get("Diffusion (SD / Flux / DALL-E)", 0.0) + gen_scores.get("Midjourney / Photoreal AI", 0.0)
        df_v = gen_scores.get("Deepfake / Face-Swap", 0.0)
        gan_v = gen_scores.get("GAN (StyleGAN)", 0.0)

        mapping = {
            "Human Real": human_v,
            "Gen AI": gen_v,
            "Deepfake": df_v,
            "GAN": gan_v,
        }
        for key, val in mapping.items():
            lbl, bg, fill, _ = self._rows[key]
            lbl.setText(f"{val:.1f}%")
            bar_w = max(90, bg.width())
            fill.setFixedWidth(int(bar_w * max(0.0, min(1.0, val / 100.0))))

        self.lbl_meta_short.setText(meta_line)
        self.update()


class ForensicChecksCard(QFrame):
    """SOC diagnostic checklist highlighting exact AI artifacts & provenance findings."""

    SHORT_TITLES = {
        "Dual-ViT Neural Ensemble": "Neural Ensemble",
        "2D FFT Spectral Integrity": "2D FFT Spectral",
        "Skin Pore & Edge Disparity": "Skin & Edge Texture",
        "ELA Compression & Noise": "ELA & Noise",
        "EXIF / C2PA Provenance": "EXIF / Provenance",
    }

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("CyberCard")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(12, 10, 12, 10)
        self._layout.setSpacing(6)

        hdr = QLabel("AI ARTIFACT & ANOMALY INSPECTOR")
        hdr.setObjectName("SectionHdr")
        self._layout.addWidget(hdr)

        self._rows: List[Tuple[QLabel, QLabel, QLabel]] = []
        for _ in range(5):
            row = QHBoxLayout()
            row.setSpacing(8)
            ico = QLabel()
            ico.setFixedSize(16, 16)
            ico.setPixmap(qta.icon("fa5s.circle", color="#334155").pixmap(13, 13))
            title_lbl = QLabel("Pending scan")
            title_lbl.setMinimumWidth(120)
            title_lbl.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 700;")
            detail_lbl = QLabel("--")
            detail_lbl.setStyleSheet("color: #475569; font-family: 'Consolas'; font-size: 10px;")
            detail_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(ico)
            row.addWidget(title_lbl)
            row.addWidget(detail_lbl, 1)
            self._layout.addLayout(row)
            self._rows.append((ico, title_lbl, detail_lbl))

    def reset(self) -> None:
        for ico, title_lbl, detail_lbl in self._rows:
            ico.setPixmap(qta.icon("fa5s.circle", color="#334155").pixmap(13, 13))
            title_lbl.setText("Pending scan")
            title_lbl.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 700;")
            detail_lbl.setText("--")
            detail_lbl.setStyleSheet("color: #475569; font-family: 'Consolas'; font-size: 10px;")

    def set_checks(self, checks: List[Tuple[str, str, str]]) -> None:
        icon_map = {
            "ok": ("fa5s.check-circle", "#00E676", "#E2E8F0"),
            "warn": ("fa5s.exclamation-triangle", "#FFB300", "#FDE68A"),
            "alert": ("fa5s.times-circle", "#FF2E54", "#FECDD3"),
        }
        for idx, (ico, title_lbl, detail_lbl) in enumerate(self._rows):
            if idx >= len(checks):
                ico.setPixmap(qta.icon("fa5s.minus-circle", color="#334155").pixmap(13, 13))
                title_lbl.setText("--")
                detail_lbl.setText("")
                continue
            name, status, detail = checks[idx]
            short_name = self.SHORT_TITLES.get(name, name)
            ic_name, ic_col, txt_col = icon_map.get(status, ("fa5s.info-circle", "#00E5FF", "#E2E8F0"))
            ico.setPixmap(qta.icon(ic_name, color=ic_col).pixmap(14, 14))
            title_lbl.setText(short_name)
            title_lbl.setStyleSheet(f"color: {txt_col}; font-size: 11px; font-weight: 700;")
            detail_lbl.setText(detail)
            detail_lbl.setStyleSheet(f"color: {ic_col}; font-family: 'Consolas'; font-size: 10px;")


class LiveSparklineWidget(QFrame):
    """Real-time scrolling telemetry signal stream for Live Surveillance."""

    def __init__(self, max_points: int = 80, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.setObjectName("CyberCard")
        self.setMinimumHeight(130)
        self._history: deque[float] = deque(maxlen=max_points)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        hdr = QHBoxLayout()
        t = QLabel("LIVE SIGNAL STREAM // HUMAN CONFIDENCE")
        t.setObjectName("SectionHdr")
        self.lbl_cur = QLabel("--")
        self.lbl_cur.setStyleSheet("color: #00E5FF; font-family: 'Consolas'; font-weight: 700; font-size: 11px;")
        hdr.addWidget(t)
        hdr.addStretch()
        hdr.addWidget(self.lbl_cur)
        lay.addLayout(hdr)
        lay.addStretch()

    def push_human_score(self, human_pct: float) -> None:
        self._history.append(max(0.0, min(100.0, human_pct)))
        self.lbl_cur.setText(f"{human_pct:.1f}% HUMAN")
        self.update()

    def clear(self) -> None:
        self._history.clear()
        self.lbl_cur.setText("--")
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(14, 34, max(20, self.width() - 28), max(20, self.height() - 46))
        p.setPen(QPen(QColor("#142034"), 1, Qt.DotLine))
        for frac in (0.25, 0.5, 0.75):
            y_g = rect.top() + rect.height() * frac
            p.drawLine(QPointF(rect.left(), y_g), QPointF(rect.right(), y_g))

        if len(self._history) < 2:
            return

        pts = list(self._history)
        step_x = rect.width() / max(1, len(pts) - 1)
        path = QPainterPath()
        fill_path = QPainterPath()
        for i, val in enumerate(pts):
            x = rect.left() + i * step_x
            y = rect.bottom() - (val / 100.0) * rect.height()
            if i == 0:
                path.moveTo(x, y)
                fill_path.moveTo(x, rect.bottom())
                fill_path.lineTo(x, y)
            else:
                path.lineTo(x, y)
                fill_path.lineTo(x, y)

        last_x = rect.left() + (len(pts) - 1) * step_x
        fill_path.lineTo(last_x, rect.bottom())
        fill_path.closeSubpath()

        last_val = pts[-1]
        col = QColor("#00E676") if last_val >= 62 else (QColor("#FF2E54") if last_val <= 38 else QColor("#FFB300"))

        grad = QLinearGradient(0, rect.top(), 0, rect.bottom())
        c_top = QColor(col)
        c_top.setAlpha(65)
        c_bot = QColor(col)
        c_bot.setAlpha(5)
        grad.setColorAt(0.0, c_top)
        grad.setColorAt(1.0, c_bot)
        p.fillPath(fill_path, grad)

        p.setPen(QPen(col, 2.2))
        p.drawPath(path)
