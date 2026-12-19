"""Core forensic pipeline, metadata, frequency, database, and PDF export tests."""

from pathlib import Path
import numpy as np
from PIL import Image, PngImagePlugin

from facetruth.core.frequency import analyze_frequency
from facetruth.core.metadata import inspect_metadata
from facetruth.core.pipeline import ForensicPipeline
from facetruth.core.quality import evaluate_face_quality
from facetruth.services.database import HistoryDatabase
from facetruth.services.report_pdf import export_forensic_pdf


def test_quality_and_frequency_metrics() -> None:
    rng = np.random.default_rng(42)
    synthetic_rgb = rng.integers(30, 220, size=(256, 256, 3), dtype=np.uint8)

    q = evaluate_face_quality(synthetic_rgb, 200, 200)
    assert 0.0 <= q.overall_score <= 100.0
    assert q.resolution_ok is True

    freq = analyze_frequency(synthetic_rgb)
    assert 0.0 <= freq.spectral_anomaly_score <= 100.0
    assert 0.0 <= freq.ela_score <= 100.0
    assert 0.0 <= freq.noise_consistency <= 100.0
    assert freq.fft_preview is not None and freq.fft_preview.shape == (256, 256, 3)
    assert freq.ela_preview is not None and freq.ela_preview.shape == (256, 256, 3)


def test_metadata_detects_ai_png_chunk(tmp_path: Path) -> None:
    img_path = tmp_path / "ai_sample.png"
    img = Image.fromarray(np.full((128, 128, 3), 140, dtype=np.uint8))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "portrait photo, Steps: 25, Model: Flux")
    img.save(img_path, pnginfo=meta)

    report = inspect_metadata(str(img_path))
    assert report.ai_software_detected is not None
    assert report.integrity_score < 25.0


def test_end_to_end_pipeline_db_and_pdf(tmp_path: Path) -> None:
    img_path = tmp_path / "portrait_test.png"
    arr = np.full((320, 320, 3), 120, dtype=np.uint8)
    arr[80:240, 80:240] = 190
    Image.fromarray(arr).save(img_path)

    pipeline = ForensicPipeline()
    result = pipeline.analyze_image_file(str(img_path), generate_xai=True)

    assert result.error is None
    assert len(result.faces) >= 1
    assert abs((result.overall_ai_percent + result.overall_human_percent) - 100.0) <= 0.2
    assert result.faces[0].heatmap_rgb is not None
    assert len(result.faces[0].forensic_checks) == 5
    assert 0.0 <= result.faces[0].frequency.texture_anomaly_score <= 100.0

    db = HistoryDatabase(db_path=tmp_path / "history.db")
    row_id = db.save_result(result)
    assert row_id > 0
    rows = db.list_recent(10)
    assert len(rows) == 1
    assert rows[0].source_path == str(img_path)

    pdf_out = tmp_path / "report.pdf"
    export_forensic_pdf(result, str(pdf_out))
    assert pdf_out.exists() and pdf_out.stat().st_size > 1500
