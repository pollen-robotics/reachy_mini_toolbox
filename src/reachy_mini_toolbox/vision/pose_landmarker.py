"""Pose Landmarker detecting people and their 33 body landmarks, like MediaPipe's.

This is MediaPipe's pose landmarker with its lite models (BlazePose GHUM Lite),
the landmark model without its unused segmentation branch:
a detector finds people, then the landmark model runs on a crop rotated so the
body stands up. While a person stays in view, the crop of the next frame comes
from the current landmarks, so the detector only runs when people are missing.
Both are Google's original ``.tflite`` files, run with LiteRT.

``detect`` returns a result shaped like MediaPipe's, so code written for
MediaPipe's ``PoseLandmarker`` reads it unchanged.
"""

from enum import IntEnum
from typing import List, NamedTuple, Optional

import numpy as np

from reachy_mini_toolbox.vision._models import get_model_path
from reachy_mini_toolbox.vision._onnx import (
    LandmarkList,
    LiteRTModel,
    crop_rect,
    cv2,
    normalize_angle,
    rotation,
)
from reachy_mini_toolbox.vision._scheduler import FrameScheduler
from reachy_mini_toolbox.vision._tracking import RoiTracker

_DETECTOR_INPUT_SIZE = 224
_LANDMARK_INPUT_SIZE = 256
_NUM_LANDMARKS = 33  # the model gives 39: 33 body landmarks, then 6 auxiliary ones
_DETECTION_SCORE = 0.5  # MediaPipe's min_pose_detection_confidence
_DETECTION_NMS = 0.3  # MediaPipe's min_suppression_threshold
_ROI_SCALE = 1.25  # the crop is this much larger than the detected body circle
_HEATMAP_KERNEL = 7  # MediaPipe refines landmarks in this window of the heatmap
_HEATMAP_MIN_CONFIDENCE = 0.5
# Outputs of the landmark model used here, told apart by their size: Google's
# model also has a segmentation mask, which is not used.
_LANDMARK_OUTPUTS = {
    39 * 5: "landmarks",
    1: "presence",
    64 * 64 * 39: "heatmap",
    39 * 3: "world",
}


class PoseLandmark(IntEnum):
    """Indices of the 33 pose landmarks, named as in MediaPipe's ``PoseLandmark``."""

    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


class PoseLandmarkPoint(NamedTuple):
    """One pose landmark, with the fields of MediaPipe's landmarks.

    ``visibility`` is the probability that the point is in view and not hidden,
    ``presence`` the probability that it is in the frame.
    """

    x: float
    y: float
    z: float
    visibility: float
    presence: float


class PoseLandmarkerResult(NamedTuple):
    """The people in a frame, with the fields of MediaPipe's result.

    Each list has one entry per person. ``pose_landmarks`` are normalized to
    [0, 1] in the image (not mirrored), with ``z`` in the scale of ``x``.
    ``pose_world_landmarks`` are in meters, around the center of the hips.
    ``segmentation_masks`` is always None, as in MediaPipe by default.
    """

    pose_landmarks: List[List[PoseLandmarkPoint]]
    pose_world_landmarks: List[List[PoseLandmarkPoint]]
    segmentation_masks: Optional[list] = None


class _Pose(NamedTuple):
    """One person found by the landmark model."""

    points: np.ndarray  # (39, 5): x, y, z in pixels, visibility, presence
    world: np.ndarray  # (33, 3) landmarks in meters


def _detector_anchors():
    """Return the 2254 SSD anchor centers of the 224x224 pose detector."""
    anchors = []
    for grid, per_cell in ((28, 2), (14, 2), (7, 6)):
        ys, xs = np.mgrid[0:grid, 0:grid]
        centers = np.stack([(xs.ravel() + 0.5) / grid, (ys.ravel() + 0.5) / grid], 1)
        anchors.append(np.repeat(centers, per_cell, axis=0))
    return np.concatenate(anchors)


def _sigmoid(x):
    """Return the logistic function of ``x``."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def _rect_from_alignment(center, end):
    """Return the crop rect of a body around ``center`` reaching ``end``, as MediaPipe does.

    The crop is upright along ``center`` -> ``end``, and its side is the
    diameter of the circle through ``end``, enlarged by ``_ROI_SCALE``.
    """
    angle = normalize_angle(
        np.pi / 2 - np.arctan2(-(end[1] - center[1]), end[0] - center[0])
    )
    side = 2 * np.hypot(*(np.asarray(end) - center)) * _ROI_SCALE
    # Keep a degenerate rect usable by the crop.
    return (center[0], center[1], max(side, 1.0), angle)


def _weighted_nms(boxes, keypoints, scores, threshold):
    """MediaPipe's weighted non-maximum suppression.

    Overlapping detections are averaged, weighted by their scores. Returns the
    keypoints of the merged detections, most confident first.
    """
    order = np.argsort(-scores)
    merged = []
    while len(order):
        top = boxes[order[0]]
        lo = np.maximum(top[:2], boxes[order, :2])
        hi = np.minimum(top[2:], boxes[order, 2:])
        inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
        areas = np.prod(boxes[order, 2:] - boxes[order, :2], axis=1)
        top_area = np.prod(top[2:] - top[:2])
        iou = inter / np.maximum(top_area + areas - inter, 1e-9)
        group = order[iou > threshold]
        if len(group) == 0:
            group = order[:1]
        weights = scores[group] / scores[group].sum()
        merged.append(np.tensordot(weights, keypoints[group], axes=1))
        order = order[iou <= threshold]
    return merged


def _output_indices(shapes):
    """Return the index of each used output of the landmark model, from their shapes.

    The heatmap is optional: without it, landmarks are not refined.
    """
    outputs = {}
    for i, shape in enumerate(shapes):
        name = _LANDMARK_OUTPUTS.get(int(np.prod(shape)))
        if name:
            outputs[name] = i
    missing = {"landmarks", "presence", "world"} - set(outputs)
    if missing:
        raise ValueError(f"The pose landmark model has no {sorted(missing)} output")
    return outputs


def _refine_with_heatmap(points, heatmap):
    """Move landmarks to the center of their heatmap peak, as MediaPipe does.

    ``points`` are normalized to the crop, ``heatmap`` is (64, 64, 39) logits.
    """
    size = heatmap.shape[0]
    offset = (_HEATMAP_KERNEL - 1) // 2
    for i, (x, y) in enumerate(points[:, :2]):
        col, row = int(x * size), int(y * size)
        if not (0 <= col < size and 0 <= row < size):
            continue
        r0, r1 = max(0, row - offset), min(size, row + offset + 1)
        c0, c1 = max(0, col - offset), min(size, col + offset + 1)
        confidence = _sigmoid(heatmap[r0:r1, c0:c1, i])
        total = confidence.sum()
        if confidence.max() >= _HEATMAP_MIN_CONFIDENCE and total > 0:
            rows, cols = np.mgrid[r0:r1, c0:c1]
            points[i, 0] = (cols * confidence).sum() / size / total
            points[i, 1] = (rows * confidence).sum() / size / total
    return points


class PoseLandmarker(RoiTracker):
    """Pose Landmarker detecting people and their 33 body landmarks."""

    # Keep the crop while it moves by less than 10% of its size: a 1% change
    # of the crop moves the landmarks by about 4% of the shoulder width, so
    # following every change makes still people jitter (see RoiTracker).
    roi_hold = 0.1

    def __init__(
        self,
        num_poses=1,
        tracking=True,
        num_threads=2,
        max_rate=None,
        background=False,
    ):
        """Initialize the Pose Landmarker.

        Models are downloaded once and cached, see ``REACHY_MINI_TOOLBOX_CACHE``.

        Args:
            num_poses: Maximum number of people to detect, as in MediaPipe.
            tracking: Follow people from one frame to the next instead of
                detecting them in every frame: steadier landmarks and much less
                CPU. Set to False when images are unrelated stills.
            num_threads: CPU threads for each model. On a Raspberry Pi CM4
                tracking one person at 10 fps, 1 takes about 71 ms per frame
                and 19% of the CPU, 2 about 49 ms and 23%. With 2, two people
                are still tracked at about 10 fps. 0 uses all cores.
            max_rate: Run the models at most this many times per second, and
                return the previous result in between.
            background: Run the models in a background thread on the latest
                frame given, so calls never wait for them and return the latest
                result. Call ``close()`` or use the landmarker as a context
                manager to stop it.

        """
        self.max_objects = num_poses
        self.tracking = tracking
        self.presence_threshold = 0.5  # MediaPipe's min_pose_presence_confidence
        self._detector = LiteRTModel(
            get_model_path("pose_detector.tflite"), num_threads
        )
        self._load_landmarker(
            get_model_path("pose_landmarks_detector_lite_noseg.tflite"), num_threads
        )
        self._anchors = _detector_anchors()
        self._init_tracking()
        self._scheduler = FrameScheduler(self._process, max_rate, background)

    def close(self):
        """Stop the background thread, if any."""
        self._scheduler.close()

    def __enter__(self):
        """Return the landmarker."""
        return self

    def __exit__(self, *exc):
        """Stop the background thread, if any."""
        self.close()

    def _detect(self, img):
        """Return crop rects for the people found in ``img``, most confident first."""
        h, w = img.shape[:2]
        size = _DETECTOR_INPUT_SIZE
        scale = size / max(h, w)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (size - nw) // 2, (size - nh) // 2
        padded = np.zeros((size, size, 3), np.uint8)
        # Bilinear, as MediaPipe resizes this input.
        padded[top : top + nh, left : left + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        # The detector takes values in [-1, 1].
        regressors, logits = self._detector(
            (padded[None].astype(np.float32) - 127.5) / 127.5
        )
        scores = _sigmoid(logits[0, :, 0])
        keep = np.flatnonzero(scores >= _DETECTION_SCORE)
        if len(keep) == 0:
            return []

        # Decode boxes and the 4 keypoints to image pixels. Keypoint 0 is the
        # center of the hips, keypoint 1 sets the size and rotation of the body.
        reg = regressors[0, keep] / size
        anchors = self._anchors[keep]
        offset = np.array([left, top]) / size
        to_pixels = size / scale
        centers = (reg[:, :2] + anchors - offset) * to_pixels
        sizes = reg[:, 2:4] * to_pixels
        keypoints = (
            reg[:, 4:].reshape(-1, 4, 2) + anchors[:, None] - offset
        ) * to_pixels
        boxes = np.c_[centers - sizes / 2, centers + sizes / 2]
        return [
            _rect_from_alignment(k[0], k[1])
            for k in _weighted_nms(boxes, keypoints, scores[keep], _DETECTION_NMS)
        ]

    def _load_landmarker(self, path, num_threads):
        """Load the landmark model at ``path`` and find its outputs."""
        self._landmarker = LiteRTModel(path, num_threads)
        self._outputs = _output_indices(self._landmarker.output_shapes)

    def _landmarks(self, img, rect):
        """Run the landmark model on ``rect``: a ``_Pose`` and the presence score."""
        # Outside the image, the crop repeats its edge pixels, as in MediaPipe.
        crop, to_image = crop_rect(img, rect, _LANDMARK_INPUT_SIZE, replicate=True)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        outputs = self._landmarker(crop[None].astype(np.float32) / 255.0)
        raw, presence, world = (
            outputs[self._outputs[name]] for name in ("landmarks", "presence", "world")
        )
        raw = raw.reshape(-1, 5)
        points = raw[:, :3] / _LANDMARK_INPUT_SIZE
        if "heatmap" in self._outputs:
            heatmap = outputs[self._outputs["heatmap"]]
            points = _refine_with_heatmap(points, heatmap[0])
        xy = (points[:, :2] * _LANDMARK_INPUT_SIZE) @ to_image[:, :2].T + to_image[:, 2]
        z = points[:, 2] * rect[2]
        # World landmarks come in the crop's axes: rotate them as the image's,
        # as MediaPipe's WorldLandmarkProjectionCalculator does.
        world = world.reshape(-1, 3)[:_NUM_LANDMARKS].copy()
        world[:, :2] = world[:, :2] @ rotation(rect[3]).T
        pose = _Pose(np.c_[xy, z, _sigmoid(raw[:, 3:5])], world)
        return pose, float(np.ravel(presence)[0])

    def _next_rect(self, pose):
        """Return the crop rect of the next frame, from the 2 auxiliary landmarks."""
        return _rect_from_alignment(pose.points[33, :2], pose.points[34, :2])

    def _process(self, img):
        """Run the models on one frame: a ``_Pose`` for each person and the frame size."""
        poses = self._track(img)
        h, w = img.shape[:2]
        return poses, w, h

    def detect(self, img):
        """Detect the people in a BGR camera frame and their 33 landmarks.

        Args:
            img: BGR image, as ``reachy_mini.media.get_frame()`` returns it.

        Returns:
            A ``PoseLandmarkerResult``, with empty lists if nobody is found.
            Index each person's landmarks with ``PoseLandmark``.

        """
        result = self._scheduler(img)
        if result is None:
            return PoseLandmarkerResult([], [])
        poses, w, h = result
        landmarks, world = [], []
        for pose in poses:
            p = pose.points[:_NUM_LANDMARKS]
            person = LandmarkList(
                PoseLandmarkPoint(x / w, y / h, z / w, v, pr)
                for x, y, z, v, pr in p.tolist()
            )
            person.image_size = (w, h)
            landmarks.append(person)
            # MediaPipe copies visibility and presence to the world landmarks.
            world.append(
                LandmarkList(
                    PoseLandmarkPoint(x, y, z, v, pr)
                    for (x, y, z), (v, pr) in zip(
                        pose.world.tolist(), p[:, 3:5].tolist()
                    )
                )
            )
        return PoseLandmarkerResult(landmarks, world)

    def detect_for_video(self, img, timestamp_ms=None):
        """Run ``detect``: tracking already follows people between frames."""
        return self.detect(img)
