# FaceTruth AI — AI vs Human Face Forensics Desktop App

A Python desktop application for multi-face detection and **AI-Generated / Deepfake vs. Real Human** forensic analysis. Built with PyQt5, OpenCV, and ONNX Runtime, it combines Vision Transformer inference with explainability heatmaps, frequency-domain analysis, Error Level Analysis (ELA), metadata inspection, live webcam smoothing, batch scanning, SQLite history, and PDF/JSON reporting.

## Key Features

- **Multi-Face Detection & Alignment (YuNet ONNX):** Detects multiple faces per image or frame and crops each with portrait margin (hairline, skin, lighting context).
- **Calibrated AI % vs. Human % Scoring (ViT ONNX):** Classifies faces using a primary CommunityForensics ViT-Small engine plus a secondary sub-type model distinguishing **Artificial**, **Deepfake**, and **Real Human** faces.
- **Forensic Lens Switcher:** Switch between:
  - Original image with face bounding boxes
  - XAI occlusion heatmap
  - 2D FFT frequency spectrum
  - Error Level Analysis (ELA)
- **Metadata & Provenance Inspector:** Inspects EXIF camera metadata and checks for embedded AI generator signatures (Stable Diffusion, ComfyUI, Midjourney, DALL-E, Firefly, C2PA).
- **Live Webcam Mode:** Real-time camera feed with exponential moving average (EMA) temporal smoothing.
- **Batch Folder Scanner:** Scans directories of images and exports CSV summaries.
- **Audit History & Reporting:** Stores scan records locally in SQLite and exports forensic PDF and JSON reports.

## Project Structure

```text
facetruth-ai/
├── run_app.py                 # Application entry point (loads onnxruntime before PyQt5)
├── run_app.bat                # Windows quick launcher
├── pyproject.toml             # Package metadata & pytest config
├── requirements.txt           # Python dependencies
├── src/facetruth/
│   ├── config.py              # Model definitions, paths & forensic thresholds
│   ├── main.py                # App bootstrap
│   ├── core/
│   │   ├── face_detector.py   # YuNet ONNX face detection
│   │   ├── classifier.py      # ViT ONNX classification & calibration
│   │   ├── frequency.py       # 2D FFT spectral & ELA forensics
│   │   ├── metadata.py        # EXIF & AI provenance inspection
│   │   ├── quality.py         # Image quality metrics
│   │   ├── models.py          # Data models
│   │   └── pipeline.py        # End-to-end forensic pipeline
│   ├── services/
│   │   ├── database.py        # SQLite history store
│   │   ├── report_pdf.py      # ReportLab PDF/JSON exporter
│   │   └── worker.py          # Background worker threads
│   └── ui/
│       ├── main_window.py
│       ├── pages_batch_history.py
│       ├── pages_live_camera.py
│       ├── styles.py
│       └── widgets/
└── tests/
    ├── conftest.py
    ├── test_forensics.py
    └── test_ui.py
```

## Models

Large ONNX weights are excluded from Git via `.gitignore` and stored under `models/`:

| Role | Hugging Face Repository | File |
| --- | --- | --- |
| Face Detection | `opencv/face_detection_yunet` | `face_detection_yunet_2023mar.onnx` |
| Primary Classifier | `buildborderless/CommunityForensics-DeepfakeDet-ViT` | `onnx/model.onnx` |
| Sub-Type Classifier | `prithivMLmods/AI-vs-Deepfake-vs-Real-ONNX` | `onnx/model_quantized.onnx` |

## Setup & Usage

```powershell
# 1. Clone the repository
git clone https://github.com/abdullahshahid78907890-lang/facetruth-ai.git
cd facetruth-ai

# 2. Create a virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Launch the app
.\.venv\Scripts\python.exe run_app.py
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Disclaimer

Forensic predictions are probabilistic estimates intended for educational, research, and triage purposes. Always corroborate results with provenance and human review before making high-stakes decisions.
