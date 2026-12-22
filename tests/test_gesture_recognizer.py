"""The gesture recognizer prepares its inputs as MediaPipe does."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from reachy_mini_toolbox.vision.gesture_recognizer import (
    GESTURES,
    GestureRecognizer,
    _normalize_object,
)
from reachy_mini_toolbox.vision.hand_tracker import _Hand

MODELS = Path(__file__).parents[1] / "src/reachy_mini_toolbox/vision/models"


def test_labels_match_the_classifier():
    """GESTURES is the labels file packed in Google's classifier."""
    data = (MODELS / "canned_gesture_classifier.tflite").read_bytes()
    labels = zipfile.ZipFile(io.BytesIO(data)).read("labels.txt").decode().split()
    assert tuple(labels) == GESTURES


def test_normalize_object():
    """Landmark 0 moves to the origin and the larger of the x and y extents becomes 1."""
    rng = np.random.default_rng(0)
    points = rng.random((21, 3)) * (200, 100, 50) + (300, 400, 0)
    out = _normalize_object(points)
    assert out[0] == pytest.approx((0, 0, 0))
    assert np.ptp(out[:, :2], axis=0).max() == pytest.approx(1, abs=1e-6)
    # Scaling or moving the hand changes nothing.
    assert _normalize_object(points * 3 + 7) == pytest.approx(out, abs=1e-6)


def test_gesture_is_independent_of_the_frame_shape():
    """The same hand in pixels gives the same gesture scores in any frame."""
    pytest.importorskip("ai_edge_litert")
    recognizer = GestureRecognizer.__new__(GestureRecognizer)  # skip the hand models
    from reachy_mini_toolbox.vision._onnx import LiteRTModel

    recognizer._embedder = LiteRTModel(str(MODELS / "gesture_embedder.tflite"))
    recognizer._classifier = LiteRTModel(
        str(MODELS / "canned_gesture_classifier.tflite")
    )
    rng = np.random.default_rng(1)
    hand = _Hand(rng.random((21, 3)) * 100 + 200, 0.9, rng.random((21, 3)) * 0.1)
    wide = recognizer._gesture(hand, 1280, 720)
    square = recognizer._gesture(hand, 1280, 1280)
    assert wide.sum() == pytest.approx(1, abs=1e-5)
    assert wide == pytest.approx(square, abs=1e-6)
