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


SHAPES_GOOGLE = [(1, 195), (1, 1), (1, 256, 256, 1), (1, 64, 64, 39), (1, 117)]
SHAPES_NO_SEGMENTATION = [(1, 195), (1, 1), (1, 64, 64, 39), (1, 117)]
SHAPES_NO_HEATMAP = [(1, 195), (1, 1), (1, 117)]


def test_output_indices():
    """Outputs are found by size, with or without the segmentation and the heatmap."""
    from reachy_mini_toolbox.vision.pose_landmarker import _output_indices

    assert _output_indices(SHAPES_GOOGLE) == {
        "landmarks": 0,
        "presence": 1,
        "heatmap": 3,
        "world": 4,
    }
    assert _output_indices(SHAPES_NO_SEGMENTATION)["heatmap"] == 2
    assert "heatmap" not in _output_indices(SHAPES_NO_HEATMAP)
    with pytest.raises(ValueError):
        _output_indices([(1, 195), (1, 1)])


class _FakeModel:
    """A landmark model giving fixed outputs, and recording its input."""

    def __init__(self, shapes, heatmap_peak=None):
        self.output_shapes = shapes
        rng = np.random.default_rng(0)
        raw = np.zeros((39, 5), np.float32)
        raw[:, :3] = rng.random((39, 3)) * (256, 256, 10)
        raw[:, 3:] = 2.0  # visibility and presence logits
        self.raw = raw
        self.world = rng.random((39, 3)).astype(np.float32)
        self.heatmap = np.full((1, 64, 64, 39), -10.0, np.float32)
        if heatmap_peak is not None:
            for i, (x, y) in enumerate(raw[:, :2] / 4):
                self.heatmap[0, int(y), int(x), i] = 10.0
        self.input = None

    def __call__(self, x):
        self.input = x
        out = {
            195: self.raw.reshape(1, -1),
            1: np.array([[0.9]], np.float32),
            256 * 256: np.zeros((1, 256, 256, 1), np.float32),
            64 * 64 * 39: self.heatmap,
            117: self.world.reshape(1, -1),
        }
        return [out[int(np.prod(s))] for s in self.output_shapes]


def _landmarker(model):
    from reachy_mini_toolbox.vision.pose_landmarker import (
        PoseLandmarker,
        _output_indices,
    )

    landmarker = PoseLandmarker.__new__(PoseLandmarker)  # skip loading the models
    landmarker._landmarker = model
    landmarker._outputs = _output_indices(model.output_shapes)
    return landmarker


@pytest.mark.parametrize(
    "shapes", [SHAPES_GOOGLE, SHAPES_NO_SEGMENTATION, SHAPES_NO_HEATMAP]
)
def test_landmarks_projection(shapes):
    """Crop landmarks are projected to the image; the 39 points are kept for tracking."""
    model = _FakeModel(shapes)
    landmarker = _landmarker(model)
    img = np.full((720, 1280, 3), 128, np.uint8)
    angle = np.radians(30)
    rect = (640.0, 360.0, 512.0, angle)  # crop pixels are 2 image pixels
    pose, presence = landmarker._landmarks(img, rect)

    # The input is a float32 RGB crop in [0, 1].
    assert model.input.shape == (1, 256, 256, 3)
    assert model.input.dtype == np.float32
    assert model.input.max() == pytest.approx(128 / 255)

    assert presence == pytest.approx(0.9)  # already a probability
    assert pose.points.shape == (39, 5)  # auxiliary landmarks 33 and 34 kept
    c, s = np.cos(angle), np.sin(angle)
    local = (model.raw[:, :2] - 128) * 2
    expected = local @ np.array([[c, -s], [s, c]]).T + (640, 360)
    if "heatmap" not in landmarker._outputs:
        assert pose.points[:, :2] == pytest.approx(expected, abs=1e-3)
    assert pose.points[:, 2] == pytest.approx(model.raw[:, 2] / 256 * 512, abs=1e-3)
    assert pose.points[:, 3:] == pytest.approx(1 / (1 + np.exp(-2.0)))
    # World landmarks: the 33 public ones, rotated into the image's axes.
    assert pose.world.shape == (33, 3)
    world = model.world[:33]
    assert pose.world[:, :2] == pytest.approx(
        world[:, :2] @ np.array([[c, -s], [s, c]]).T, abs=1e-6
    )
    assert pose.world[:, 2] == pytest.approx(world[:, 2])


def test_heatmap_refines_landmarks():
    """With a heatmap, landmarks move to its peaks; without one, they are kept."""
    model = _FakeModel(SHAPES_NO_SEGMENTATION, heatmap_peak=True)
    img = np.zeros((256, 256, 3), np.uint8)
    rect = (128.0, 128.0, 256.0, 0.0)  # crop pixels are image pixels
    pose, _ = _landmarker(model)._landmarks(img, rect)
    cells = np.floor(model.raw[:, :2] / 4) * 4  # heatmap cells, 4 crop pixels each
    assert pose.points[:, :2] == pytest.approx(cells, abs=0.05)


def test_arguments_and_result_types(monkeypatch):
    """presence_threshold is an argument; results use MediaPipe's landmark types."""
    from reachy_mini_toolbox.vision import Landmark, NormalizedLandmark
    from reachy_mini_toolbox.vision import pose_landmarker as module

    monkeypatch.setattr(module, "get_model_path", lambda name: name)
    monkeypatch.setattr(module, "LiteRTModel", lambda path, threads: None)
    monkeypatch.setattr(module.PoseLandmarker, "_load_landmarker", lambda *args: None)
    assert module.PoseLandmarker().presence_threshold == 0.5
    landmarker = module.PoseLandmarker(num_poses=2, presence_threshold=0.7)
    assert (landmarker.max_objects, landmarker.presence_threshold) == (2, 0.7)

    points = np.c_[np.full((39, 3), 64.0), np.full((39, 2), 0.9)]
    pose = module._Pose(points, np.zeros((33, 3)))
    landmarker._scheduler = lambda img: ([pose], 128, 72)
    for result in (landmarker.detect(None), landmarker.detect_for_video(None, 0)):
        point = result.pose_landmarks[0][PoseLandmark.NOSE]
        assert isinstance(point, NormalizedLandmark)
        assert point == pytest.approx((0.5, 64 / 72, 0.5, 0.9, 0.9))
        world = result.pose_world_landmarks[0][0]
        assert isinstance(world, Landmark)
        assert (world.visibility, world.presence) == pytest.approx((0.9, 0.9))
