"""Landmarks have the fields of MediaPipe's ``NormalizedLandmark`` and ``Landmark``."""

import numpy as np

from reachy_mini_toolbox.vision import Landmark, NormalizedLandmark
from reachy_mini_toolbox.vision._utils import to_landmarks


def test_fields():
    """Both types have MediaPipe's five fields; the last two default to None."""
    for cls in (NormalizedLandmark, Landmark):
        assert cls._fields == ("x", "y", "z", "visibility", "presence")
        point = cls(0.1, 0.2, 0.3)
        assert (point.visibility, point.presence) == (None, None)


def test_to_landmarks_normalizes():
    """Pixel points are normalized by the frame size, with z in the scale of x."""
    landmarks = to_landmarks(np.array([[64.0, 36.0, 12.8]]), 128, 72)
    assert isinstance(landmarks[0], NormalizedLandmark)
    assert np.allclose(landmarks.landmark[0][:3], (0.5, 0.5, 0.1))
    assert landmarks.image_size == (128, 72)
