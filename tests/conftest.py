"""Pytest configuration: preload onnxruntime before pytest-qt imports PyQt5 on Windows."""

import onnxruntime  # noqa: F401
