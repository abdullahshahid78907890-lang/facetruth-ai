"""GUI smoke tests for FaceTruth AI Cyber Forensics Console."""

import os
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from facetruth.ui.main_window import MainWindow
from facetruth.ui.widgets.cyber_gauges import (
    CyberHeroGauge,
    CyberRadarCard,
    ForensicChecksCard,
    LiveSparklineWidget,
    MiniCircleGauge,
)


def test_cyber_widgets_render(qtbot) -> None:
    hero = CyberHeroGauge()
    qtbot.addWidget(hero)
    hero.set_scores(71.5, 28.5, "ai")
    hero.repaint()

    mini = MiniCircleGauge("Face Quality", "#00D4FF")
    qtbot.addWidget(mini)
    mini.set_value(88.0)
    mini.repaint()

    radar = CyberRadarCard()
    qtbot.addWidget(radar)
    radar.set_telemetry(
        {"Neural AI": 71.5, "Deepfake": 12.0, "Spectral": 40.0, "ELA Anomaly": 22.0, "Skin Smooth": 55.0},
        {"Human Made (Real)": 28.5, "Diffusion (SD / Flux / DALL-E)": 40.0, "Midjourney / Photoreal AI": 20.0, "Deepfake / Face-Swap": 10.0, "GAN (StyleGAN)": 1.5},
        "JPEG • No Camera EXIF",
    )
    radar.repaint()

    spark = LiveSparklineWidget()
    qtbot.addWidget(spark)
    spark.push_human_score(95.0)
    spark.push_human_score(97.0)
    spark.repaint()

    checks = ForensicChecksCard()
    qtbot.addWidget(checks)
    checks.set_checks([
        ("Dual-ViT Neural Ensemble", "alert", "CF 66% • DF 72%"),
        ("2D FFT Spectral Integrity", "ok", "Natural Roll-off (10/100)"),
    ])
    checks.repaint()


def test_main_window_initializes_and_renders_frame(qtbot) -> None:
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    qtbot.waitUntil(lambda: win.pipeline is not None, timeout=30000)
    assert "ONLINE" in win.lbl_engine.text()

    dummy_rgb = np.full((320, 320, 3), 128, dtype=np.uint8)
    res = win.pipeline.analyze_bgr(dummy_rgb[:, :, ::-1], source_path="smoke_test", generate_xai=False)
    win.canvas.set_analysis_result(dummy_rgb, res, is_bgr=False)
    win._display_face_metrics(res, 0)
    assert win.hero_gauge._ai_pct is not None

    # Exercise biometric ray-mesh HUD rendering with landmarks
    from facetruth.core.models import FaceBox
    demo_box = FaceBox(
        x=70, y=60, w=160, h=200, confidence=0.99,
        landmarks=[(115.0, 125.0), (185.0, 125.0), (150.0, 165.0), (125.0, 205.0), (175.0, 205.0)],
    )
    res.faces[0].box = demo_box
    res.faces[0].is_full_frame_fallback = False
    win.canvas.set_analysis_result(dummy_rgb, res, is_bgr=False)
    win.canvas.repaint()

    win._switch_page(1)
    assert win.pages.currentIndex() == 1
    win._switch_page(0)
    win.close()
