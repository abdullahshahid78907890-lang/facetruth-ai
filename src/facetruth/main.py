"""Application entry point for FaceTruth AI."""

import sys
import onnxruntime  # noqa: F401 - must load before PyQt5 on Windows to prevent DLL conflict
from PyQt5.QtWidgets import QApplication

from facetruth.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("FaceTruth AI")
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
