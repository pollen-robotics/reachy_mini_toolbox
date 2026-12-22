"""The pose landmarker decodes MediaPipe's pose models as MediaPipe does."""

import numpy as np
import pytest

from reachy_mini_toolbox.vision._tracking import _close
from reachy_mini_toolbox.vision.pose_landmarker import (
    PoseLandmark,
    _detector_anchors,
    _rect_from_alignment,
    _refine_with_heatmap,
    _weighted_nms,
)


def test_anchors_match_the_detector_output():
    """The detector gives 2254 boxes: one per anchor, in the same order."""
    anchors = _detector_anchors()
    assert anchors.shape == (2254, 2)
    assert anchors[0] == pytest.approx((0.5 / 28, 0.5 / 28))
    assert anchors[-1] == pytest.approx((6.5 / 7, 6.5 / 7))


def test_landmark_names():
    """The 33 landmarks are named as in MediaPipe."""
    assert len(PoseLandmark) == 33
    assert PoseLandmark.LEFT_SHOULDER == 11
    assert PoseLandmark.RIGHT_FOOT_INDEX == 32


@pytest.mark.parametrize("degrees", [0, 30, -45, 90, 180])
def test_rect_from_alignment(degrees):
    """The crop is centered on the hips, upright along hips -> end, 2.5 times their distance."""
    a = np.radians(degrees)
    center = np.array([400.0, 300.0])
    end = center + 100 * np.array([np.sin(a), -np.cos(a)])  # "up", rotated by a
    cx, cy, side, angle = _rect_from_alignment(center, end)
    assert (cx, cy) == pytest.approx(center)
    assert side == pytest.approx(250)
    assert np.cos(angle - a) == pytest.approx(1)


def test_weighted_nms_merges_overlapping_detections():
    """Overlapping detections are averaged by score; separate ones are kept."""
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], float)
    keypoints = np.array([[[0, 0]], [[3, 0]], [[55, 55]]], float)
    scores = np.array([0.9, 0.3, 0.6])
    merged = _weighted_nms(boxes, keypoints, scores, 0.3)
    assert len(merged) == 2
    assert merged[0][0] == pytest.approx((0.75, 0))  # (0 * 0.9 + 3 * 0.3) / 1.2
    assert merged[1][0] == pytest.approx((55, 55))


def test_refine_with_heatmap():
    """A confident heatmap peak moves the landmark to it; a weak one changes nothing."""
    heatmap = np.full((64, 64, 2), -10.0)
    heatmap[20, 30, 0] = 10.0  # confident peak at column 30, row 20
    heatmap[20, 30, 1] = -1.0  # weak peak
    points = np.array([[31.5 / 64, 21.5 / 64, 0.0], [31.5 / 64, 21.5 / 64, 0.0]])
    refined = _refine_with_heatmap(points.copy(), heatmap)
    assert refined[0, :2] == pytest.approx((30 / 64, 20 / 64), abs=1e-3)
    assert refined[1] == pytest.approx(points[1])


def test_close():
    """Crops within the hold are kept; larger moves, sizes or rotations are not."""
    rect = (100.0, 100.0, 200.0, 0.0)
    assert _close(rect, (110.0, 100.0, 210.0, 0.05), 0.1)
    assert not _close(rect, (125.0, 100.0, 200.0, 0.0), 0.1)
    assert not _close(rect, (100.0, 100.0, 230.0, 0.0), 0.1)
    assert not _close(rect, (100.0, 100.0, 200.0, 0.2), 0.1)
    assert not _close(rect, (100.0, 100.0, 200.0, 0.05), 0.0)
