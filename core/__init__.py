"""
ADetailer Core - Detection and mask processing.

This module provides the core detection functionality using YOLO and MediaPipe models.
"""

from .common import PredictOutput
from .mediapipe import mediapipe_predict
from .ultralytics import ultralytics_predict

__all__ = [
    "PredictOutput",
    "mediapipe_predict",
    "ultralytics_predict",
]
