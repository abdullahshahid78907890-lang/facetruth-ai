"""SQLite local scan history persistence for FaceTruth AI."""

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import List

from facetruth.config import DB_PATH, ensure_app_dirs
from facetruth.core.models import ImageAnalysisResult


@dataclass
class ScanRecord:
    """Stored summary of a previous forensic scan."""

    id: int
    timestamp: str
    source_path: str
    face_count: int
    ai_percent: float
    human_percent: float
    verdict: str
    verdict_level: str
    inference_ms: float
    summary_json: str


class HistoryDatabase:
    """Lightweight SQLite store for scan audit trails."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        ensure_app_dirs()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    face_count INTEGER NOT NULL,
                    ai_percent REAL NOT NULL,
                    human_percent REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    verdict_level TEXT NOT NULL,
                    inference_ms REAL NOT NULL,
                    summary_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_result(self, result: ImageAnalysisResult) -> int:
        """Persist an analysis result summary and return the new row ID."""
        if result.error:
            return -1

        payload = {
            "width": result.image_width,
            "height": result.image_height,
            "camera_info": result.metadata.camera_info,
            "ai_software_detected": result.metadata.ai_software_detected,
            "faces": [
                {
                    "face_index": f.face_index,
                    "ai_percent": f.ai_percent,
                    "human_percent": f.human_percent,
                    "verdict": f.verdict,
                    "quality": f.quality.overall_score,
                }
                for f in result.faces
            ],
        }
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_history
                (timestamp, source_path, face_count, ai_percent, human_percent,
                 verdict, verdict_level, inference_ms, summary_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    result.source_path,
                    sum(0 if f.is_full_frame_fallback else 1 for f in result.faces),
                    result.overall_ai_percent,
                    result.overall_human_percent,
                    result.overall_verdict,
                    result.overall_verdict_level,
                    result.inference_ms,
                    json.dumps(payload),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_recent(self, limit: int = 100) -> List[ScanRecord]:
        """Fetch most recent scan records."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, source_path, face_count, ai_percent, human_percent,
                       verdict, verdict_level, inference_ms, summary_json
                FROM scan_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [ScanRecord(*row) for row in rows]

    def clear_history(self) -> None:
        """Delete all saved scan records."""
        with self._connect() as conn:
            conn.execute("DELETE FROM scan_history")
            conn.commit()
