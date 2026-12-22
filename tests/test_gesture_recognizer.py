"""The gesture recognizer prepares its inputs as MediaPipe does."""

import io
import zipfile

import numpy as np
import pytest

from reachy_mini_toolbox.vision.gesture_recognizer import (
    GESTURES,
    GestureRecognizer,
    _normalize_object,
)
from reachy_mini_toolbox.vision.hand_tracker import _Hand


def _model(name):
    """Return the path to a model, downloading it, or skip the test when offline."""
    from reachy_mini_toolbox.vision._models import get_model_path

    try:
        return get_model_path(name)
    except OSError as e:
        pytest.skip(f"cannot download {name}: {e}")


def test_labels_match_the_classifier():
    """GESTURES is the labels file packed in Google's classifier."""
    with open(_model("canned_gesture_classifier.tflite"), "rb") as f:
        data = f.read()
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
    from reachy_mini_toolbox.vision._utils import LiteRTModel

    recognizer._embedder = LiteRTModel(_model("gesture_embedder.tflite"), 1)
    recognizer._classifier = LiteRTModel(_model("canned_gesture_classifier.tflite"), 1)
    rng = np.random.default_rng(1)
    hand = _Hand(rng.random((21, 3)) * 100 + 200, 0.9, rng.random((21, 3)) * 0.1)
    wide = recognizer._gesture(hand, 1280, 720)
    square = recognizer._gesture(hand, 1280, 1280)
    assert wide.sum() == pytest.approx(1, abs=1e-5)
    assert wide == pytest.approx(square, abs=1e-6)


def _recognizer_without_models(monkeypatch, **kwargs):
    """Build a GestureRecognizer without loading any model."""
    from reachy_mini_toolbox.vision import gesture_recognizer, hand_tracker

    for module in (gesture_recognizer, hand_tracker):
        monkeypatch.setattr(module, "get_model_path", lambda name: name)
    monkeypatch.setattr(hand_tracker, "make_session", lambda path, threads: None)
    monkeypatch.setattr(gesture_recognizer, "LiteRTModel", lambda path, threads: None)
    return GestureRecognizer(**kwargs)


def test_arguments(monkeypatch):
    """num_hands, presence_threshold and search_rate reach the hand tracker."""
    recognizer = _recognizer_without_models(monkeypatch)
    assert (
        recognizer.num_hands,
        recognizer.presence_threshold,
        recognizer.search_rate,
    ) == (1, 0.5, None)
    recognizer = _recognizer_without_models(
        monkeypatch, num_hands=2, presence_threshold=0.7, search_rate=2.0
    )
    assert (
        recognizer.num_hands,
        recognizer.presence_threshold,
        recognizer.search_rate,
    ) == (2, 0.7, 2.0)


def test_result_types(monkeypatch):
    """Results use MediaPipe's landmark types, from recognize and recognize_for_video."""
    from reachy_mini_toolbox.vision import Landmark, NormalizedLandmark

    recognizer = _recognizer_without_models(monkeypatch)
    rng = np.random.default_rng(2)
    hand = _Hand(rng.random((21, 3)) * 100, 0.9, rng.random((21, 3)) * 0.1)
    scores = np.eye(len(GESTURES))[5]
    recognizer._scheduler = lambda img: ([hand], 128, 72, [scores])
    for result in (recognizer.recognize(None), recognizer.recognize_for_video(None, 0)):
        assert result.gestures[0][0].category_name == GESTURES[5]
        assert result.handedness[0][0].category_name == "Right"
        assert isinstance(result.hand_landmarks[0][0], NormalizedLandmark)
        assert isinstance(result.hand_world_landmarks[0][0], Landmark)
        assert (
            result.hand_world_landmarks[0].landmark[0]
            == result.hand_world_landmarks[0][0]
        )
