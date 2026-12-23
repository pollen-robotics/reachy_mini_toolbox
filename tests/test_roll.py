"""The head roll is the true angle of the eye line, whatever the frame shape."""

import numpy as np
import pytest

from reachy_mini_toolbox.vision._utils import to_landmarks
from reachy_mini_toolbox.vision.head_tracker import LEFT_EYE, RIGHT_EYE, HeadTracker

SIZES = [(1280, 720), (640, 480), (720, 720)]  # 16:9, 4:3, square
ANGLES = [-45.0, -20.0, -5.0, 0.0, 5.0, 20.0, 45.0]


def _face_landmarks(width, height, angle):
    """Return landmarks whose outer eye corners are tilted by ``angle`` degrees."""
    points = np.zeros((468, 3))
    center = np.array((width / 2, height / 2))
    half = 60 * np.array((np.cos(np.radians(angle)), np.sin(np.radians(angle))))
    points[LEFT_EYE, :2] = center - half
    points[RIGHT_EYE, :2] = center + half
    return to_landmarks(points, width, height)


@pytest.mark.parametrize("width,height", SIZES)
@pytest.mark.parametrize("angle", ANGLES)
def test_get_roll(width, height, angle):
    """get_roll returns the angle measured in pixels."""
    tracker = HeadTracker.__new__(HeadTracker)  # get_roll needs no model
    roll = tracker.get_roll(_face_landmarks(width, height, angle))
    assert np.degrees(roll) == pytest.approx(angle, abs=1e-6)


@pytest.mark.parametrize("width,height", SIZES)
@pytest.mark.parametrize("angle", ANGLES)
def test_get_head_position(width, height, angle):
    """get_head_position returns the same roll as get_roll, and the eye center."""
    landmarks = _face_landmarks(width, height, angle)
    points = np.array([(lm.x * width, lm.y * height, 0.0) for lm in landmarks])
    tracker = HeadTracker.__new__(HeadTracker)  # skip loading the models
    tracker._scheduler = lambda img: (points, width, height)
    eye_center, roll = tracker.get_head_position(None)
    assert np.degrees(roll) == pytest.approx(angle, abs=1e-6)
    assert eye_center == pytest.approx((0.0, 0.0), abs=1e-9)


def test_landmarks_without_size():
    """Landmarks without a frame size (MediaPipe's) are taken as square."""
    landmarks = list(_face_landmarks(720, 720, 20.0))  # a plain list has no size
    tracker = HeadTracker.__new__(HeadTracker)
    assert np.degrees(tracker.get_roll(landmarks)) == pytest.approx(20.0, abs=1e-6)
