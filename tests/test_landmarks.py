"""Pixel points become landmarks normalized to the frame."""

import numpy as np

from reachy_mini_toolbox.vision import NormalizedLandmark
from reachy_mini_toolbox.vision._utils import to_landmarks


def test_to_landmarks_normalizes():
    """Pixel points are normalized by the frame size, with z in the scale of x."""
    landmarks = to_landmarks(np.array([[64.0, 36.0, 12.8]]), 128, 72)
    assert isinstance(landmarks[0], NormalizedLandmark)
    assert np.allclose(landmarks.landmark[0][:3], (0.5, 0.5, 0.1))
    assert landmarks.image_size == (128, 72)
