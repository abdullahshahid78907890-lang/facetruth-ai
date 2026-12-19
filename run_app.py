"""Launcher script for FaceTruth AI."""

from pathlib import Path
import sys
import onnxruntime  # noqa: F401 - must load before PyQt5 on Windows to prevent DLL conflict

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facetruth.main import main

if __name__ == "__main__":
    raise SystemExit(main())
