"""Batch Triage Scanner and SQLite Audit Ledger pages in Cyber Office SOC style."""

import csv
from pathlib import Path
from typing import List, Optional
import qtawesome as qta
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from facetruth.core.models import ImageAnalysisResult
from facetruth.core.pipeline import ForensicPipeline
from facetruth.services.database import HistoryDatabase
from facetruth.services.worker import BatchScanThread

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def _make_kpi_card(title: str, icon_name: str, accent: str) -> tuple[QFrame, QLabel]:
    card = QFrame()
    card.setObjectName("KpiCard")
    lay = QHBoxLayout(card)
    lay.setContentsMargins(14, 10, 14, 10)
    lay.setSpacing(10)

    ico = QLabel()
    ico.setPixmap(qta.icon(icon_name, color=accent).pixmap(20, 20))
    ico.setStyleSheet("background: transparent;")

    txt_col = QVBoxLayout()
    txt_col.setSpacing(1)
    t_lbl = QLabel(title)
    t_lbl.setObjectName("SectionHdr")
    v_lbl = QLabel("0")
    v_lbl.setStyleSheet(f"color: {accent}; font-family: 'Consolas'; font-size: 16px; font-weight: 800;")
    txt_col.addWidget(t_lbl)
    txt_col.addWidget(v_lbl)

    lay.addWidget(ico)
    lay.addLayout(txt_col)
    lay.addStretch()
    return card, v_lbl


class BatchScannerPage(QWidget):
    """Automated multi-image Cyber Triage scanner with KPI counters and CSV export."""

    inspect_requested = pyqtSignal(str)

    def __init__(self, db: HistoryDatabase, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.db = db
        self.pipeline: Optional[ForensicPipeline] = None
        self._thread: Optional[BatchScanThread] = None
        self._results: List[ImageAnalysisResult] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        # Toolbar card
        bar = QFrame()
        bar.setObjectName("CyberCard")
        bar_l = QHBoxLayout(bar)
        bar_l.setContentsMargins(14, 12, 14, 12)
        bar_l.setSpacing(10)

        self.btn_folder = QPushButton("  Scan Folder")
        self.btn_folder.setObjectName("CyberPrimary")
        self.btn_folder.setCursor(Qt.PointingHandCursor)
        self.btn_folder.setIcon(qta.icon("fa5s.folder-plus", color="white"))
        self.btn_folder.clicked.connect(self._start_folder_scan)

        self.btn_stop = QPushButton("  Abort")
        self.btn_stop.setObjectName("CyberDanger")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.setIcon(qta.icon("fa5s.stop", color="white"))
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_scan)

        self.btn_csv = QPushButton("  Export CSV")
        self.btn_csv.setCursor(Qt.PointingHandCursor)
        self.btn_csv.setIcon(qta.icon("fa5s.file-csv", color="#00E5FF"))
        self.btn_csv.setEnabled(False)
        self.btn_csv.clicked.connect(self._export_csv)

        self.lbl_status = QLabel("Select a folder to scan images for AI vs Human triage.")
        self.lbl_status.setObjectName("Muted")
        self.lbl_status.setWordWrap(True)

        bar_l.addWidget(self.btn_folder)
        bar_l.addWidget(self.btn_stop)
        bar_l.addWidget(self.btn_csv)
        bar_l.addSpacing(8)
        bar_l.addWidget(self.lbl_status, 1)
        root.addWidget(bar)

        # KPI Strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        c1, self.kpi_total = _make_kpi_card("SCANNED FILES", "fa5s.images", "#00E5FF")
        c2, self.kpi_ai = _make_kpi_card("AI FLAGGED", "fa5s.exclamation-triangle", "#FF2E54")
        c3, self.kpi_human = _make_kpi_card("VERIFIED HUMAN", "fa5s.check-circle", "#00E676")
        c4, self.kpi_ms = _make_kpi_card("AVG LATENCY", "fa5s.tachometer-alt", "#FFB300")
        self.kpi_ms.setText("0 ms")
        for c in (c1, c2, c3, c4):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        root.addWidget(self.progress)

        self.table = QTableWidget(0, 6)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.setHorizontalHeaderLabels(
            ["EVIDENCE FILE", "FACES", "AI RISK %", "HUMAN %", "VERDICT", "TIME (MS)"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setColumnWidth(1, 78)
        self.table.setColumnWidth(2, 100)
        self.table.setColumnWidth(3, 100)
        self.table.setColumnWidth(4, 190)
        self.table.setColumnWidth(5, 118)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.doubleClicked.connect(self._on_row_double_click)
        root.addWidget(self.table, 1)

    def set_pipeline(self, pipeline: ForensicPipeline) -> None:
        self.pipeline = pipeline

    def _start_folder_scan(self) -> None:
        if self.pipeline is None:
            QMessageBox.information(self, "Loading", "Forensic engine is still initializing.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Evidence Folder")
        if not folder:
            return
        files = [
            str(p)
            for p in sorted(Path(folder).rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not files:
            QMessageBox.information(self, "No Images", "No supported image files found in that folder.")
            return

        self._results.clear()
        self.table.setRowCount(0)
        self.kpi_total.setText("0")
        self.kpi_ai.setText("0")
        self.kpi_human.setText("0")
        self.kpi_ms.setText("0 ms")
        self.progress.setMaximum(len(files))
        self.progress.setValue(0)
        self.btn_folder.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_csv.setEnabled(False)

        self._thread = BatchScanThread(self.pipeline, files)
        self._thread.progress.connect(self._on_progress)
        self._thread.item_done.connect(self._on_item_done)
        self._thread.completed.connect(self._on_completed)
        self._thread.failed.connect(self._on_failed)
        self._thread.start()

    def _stop_scan(self) -> None:
        if self._thread:
            self._thread.cancel()
            self.lbl_status.setText("Aborting batch triage...")

    def _on_progress(self, cur: int, total: int, filename: str) -> None:
        self.progress.setValue(cur)
        self.lbl_status.setText(f"Scanning [{cur}/{total}]: {filename}")

    def _on_item_done(self, res: ImageAnalysisResult) -> None:
        self._results.append(res)
        if not res.error:
            self.db.save_result(res)
        row = self.table.rowCount()
        self.table.insertRow(row)

        name_item = QTableWidgetItem(Path(res.source_path).name)
        name_item.setData(Qt.UserRole, res.source_path)
        face_count = sum(0 if f.is_full_frame_fallback else 1 for f in res.faces)

        self.table.setItem(row, 0, name_item)
        self.table.setItem(row, 1, QTableWidgetItem(str(face_count)))
        self.table.setItem(row, 2, QTableWidgetItem(f"{res.overall_ai_percent:.1f}%"))
        self.table.setItem(row, 3, QTableWidgetItem(f"{res.overall_human_percent:.1f}%"))

        verdict_item = QTableWidgetItem(res.overall_verdict)
        if res.overall_verdict_level == "ai":
            verdict_item.setForeground(QColor("#FF2E54"))
        elif res.overall_verdict_level == "human":
            verdict_item.setForeground(QColor("#00E676"))
        else:
            verdict_item.setForeground(QColor("#FFB300"))
        self.table.setItem(row, 4, verdict_item)
        self.table.setItem(row, 5, QTableWidgetItem(f"{res.inference_ms:.0f}"))

        total = len(self._results)
        ai_cnt = sum(1 for r in self._results if r.overall_verdict_level == "ai")
        hu_cnt = sum(1 for r in self._results if r.overall_verdict_level == "human")
        avg_ms = sum(r.inference_ms for r in self._results) / max(1, total)
        self.kpi_total.setText(str(total))
        self.kpi_ai.setText(str(ai_cnt))
        self.kpi_human.setText(str(hu_cnt))
        self.kpi_ms.setText(f"{avg_ms:.0f} ms")

    def _on_completed(self, results: list) -> None:
        self.btn_folder.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_csv.setEnabled(bool(self._results))
        ai_count = sum(1 for r in self._results if r.overall_verdict_level == "ai")
        self.lbl_status.setText(
            f"Completed {len(self._results)} targets — {ai_count} flagged as AI-Generated. Double-click any row to inspect."
        )

    def _on_failed(self, msg: str) -> None:
        self.btn_folder.setEnabled(True)
        self.btn_stop.setEnabled(False)
        QMessageBox.critical(self, "Batch Scan Error", msg)

    def _export_csv(self) -> None:
        if not self._results:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Batch CSV", "facetruth_batch.csv", "CSV Files (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file_path", "faces", "ai_percent", "human_percent", "verdict", "inference_ms"])
            for r in self._results:
                fc = sum(0 if f.is_full_frame_fallback else 1 for f in r.faces)
                writer.writerow([r.source_path, fc, r.overall_ai_percent, r.overall_human_percent, r.overall_verdict, r.inference_ms])
        QMessageBox.information(self, "Exported", f"CSV saved to:\n{path}")

    def _on_row_double_click(self, index) -> None:
        item = self.table.item(index.row(), 0)
        if item:
            path = item.data(Qt.UserRole)
            if path and Path(path).exists():
                self.inspect_requested.emit(path)


class HistoryPage(QWidget):
    """Persistent SQLite SOC Audit Ledger."""

    inspect_requested = pyqtSignal(str)

    def __init__(self, db: HistoryDatabase, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.db = db

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        top = QFrame()
        top.setObjectName("CyberCard")
        top_l = QHBoxLayout(top)
        top_l.setContentsMargins(14, 10, 14, 10)
        top_l.setSpacing(10)

        ico = QLabel()
        ico.setPixmap(qta.icon("fa5s.database", color="#00E5FF").pixmap(18, 18))
        ico.setStyleSheet("background: transparent;")

        title = QLabel("FORENSIC AUDIT LEDGER  (Double-click any record to re-open target)")
        title.setObjectName("SectionHdr")

        btn_refresh = QPushButton("  Refresh")
        btn_refresh.setCursor(Qt.PointingHandCursor)
        btn_refresh.setIcon(qta.icon("fa5s.sync-alt", color="#00E5FF"))
        btn_refresh.clicked.connect(self.refresh)

        btn_clear = QPushButton("  Clear Ledger")
        btn_clear.setObjectName("CyberDanger")
        btn_clear.setCursor(Qt.PointingHandCursor)
        btn_clear.setIcon(qta.icon("fa5s.trash-alt", color="white"))
        btn_clear.clicked.connect(self._clear)

        top_l.addWidget(ico)
        top_l.addWidget(title, 1)
        top_l.addWidget(btn_refresh)
        top_l.addWidget(btn_clear)
        root.addWidget(top)

        # Ledger KPI row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        c1, self.kpi_total = _make_kpi_card("LOGGED SCANS", "fa5s.clipboard-list", "#00E5FF")
        c2, self.kpi_ai = _make_kpi_card("AI THREATS", "fa5s.shield-alt", "#FF2E54")
        c3, self.kpi_human = _make_kpi_card("VERIFIED HUMAN", "fa5s.user-check", "#00E676")
        for c in (c1, c2, c3):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        self.table = QTableWidget(0, 7)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.setHorizontalHeaderLabels(
            ["TIMESTAMP", "TARGET SOURCE", "FACES", "AI RISK %", "HUMAN %", "VERDICT", "MS"]
        )
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 168)
        self.table.setColumnWidth(2, 76)
        self.table.setColumnWidth(3, 100)
        self.table.setColumnWidth(4, 100)
        self.table.setColumnWidth(5, 190)
        self.table.setColumnWidth(6, 78)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.doubleClicked.connect(self._on_double_click)
        root.addWidget(self.table, 1)

    def refresh(self) -> None:
        records = self.db.list_recent(150)
        self.table.setRowCount(0)
        ai_cnt = 0
        hu_cnt = 0
        for rec in records:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(rec.timestamp))
            src_item = QTableWidgetItem(Path(rec.source_path).name if rec.source_path != "Live Webcam" else "Live Webcam")
            src_item.setData(Qt.UserRole, rec.source_path)
            self.table.setItem(row, 1, src_item)
            self.table.setItem(row, 2, QTableWidgetItem(str(rec.face_count)))
            self.table.setItem(row, 3, QTableWidgetItem(f"{rec.ai_percent:.1f}%"))
            self.table.setItem(row, 4, QTableWidgetItem(f"{rec.human_percent:.1f}%"))
            v_item = QTableWidgetItem(rec.verdict)
            if rec.verdict_level == "ai":
                v_item.setForeground(QColor("#FF2E54"))
                ai_cnt += 1
            elif rec.verdict_level == "human":
                v_item.setForeground(QColor("#00E676"))
                hu_cnt += 1
            else:
                v_item.setForeground(QColor("#FFB300"))
            self.table.setItem(row, 5, v_item)
            self.table.setItem(row, 6, QTableWidgetItem(f"{rec.inference_ms:.0f}"))

        self.kpi_total.setText(str(len(records)))
        self.kpi_ai.setText(str(ai_cnt))
        self.kpi_human.setText(str(hu_cnt))

    def _clear(self) -> None:
        self.db.clear_history()
        self.refresh()

    def _on_double_click(self, index) -> None:
        item = self.table.item(index.row(), 1)
        if item:
            path = item.data(Qt.UserRole)
            if path and Path(path).exists():
                self.inspect_requested.emit(path)
