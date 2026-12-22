"""Hand Tracker detecting hands and their 21 landmarks in camera frames.

This is the MediaPipe hand pipeline with its lite models: a palm detector
finds hands, then the hand landmark model runs on a crop rotated so the hand
points up. While a hand stays in view, the crop of the next frame comes from
the current landmarks, so the palm detector only runs when hands are missing.
Both models run on the CPU with onnxruntime and OpenCV.
"""

import time
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from reachy_mini_toolbox.vision._models import get_model_path
from reachy_mini_toolbox.vision._onnx import (
    TrackedRect,
    crop_rect,
    cv2,
    make_session,
    normalize_angle,
    rect_around,
    rotation,
    to_landmarks,
)
from reachy_mini_toolbox.vision._scheduler import FrameScheduler


class _Hand(NamedTuple):
    """One hand found by the landmark model."""

    points: np.ndarray  # (21, 3) landmarks: x, y in pixels, z in pixels / 0.4
    handedness: float  # score of a right hand, as MediaPipe's model gives it
    world: np.ndarray  # (21, 3) landmarks in meters, around the hand center


class HandLandmark(IntEnum):
    """Indices of the 21 hand landmarks, named as in MediaPipe's ``HandLandmark``."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


WRIST = HandLandmark.WRIST
INDEX_FINGER_MCP = HandLandmark.INDEX_FINGER_MCP
MIDDLE_FINGER_MCP = HandLandmark.MIDDLE_FINGER_MCP
MIDDLE_FINGER_PIP = HandLandmark.MIDDLE_FINGER_PIP
RING_FINGER_MCP = HandLandmark.RING_FINGER_MCP

_PALM_INPUT_SIZE = 192
_LANDMARK_INPUT_SIZE = 224
# MediaPipe divides the hand landmark depth by this, so that z has about the
# scale of x (kLandmarksNormalizeZ in its hand landmarks graph).
_NORMALIZE_Z = 0.4
_PALM_SCORE = 0.5
_PALM_NMS = 0.3
# Landmarks used to place the crop of the next frame (MediaPipe's partial hand).
_TRACKING_LANDMARKS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]
# While fewer hands than ``num_hands`` are tracked, look for new ones this often.
_REDETECT_EVERY = 10
# While no hand is tracked, the palm detector runs at most this many times per
# second: an empty view then costs about a quarter of a CM4 core, instead of a
# whole core, and a hand that comes into view is found within half a second.
_SEARCH_RATE = 2.0
# For this long after losing a tracked face or hand, the detector runs on every
# frame, to catch it again quickly if it only moved fast or was hidden briefly.
_LOST_GRACE = 0.5  # seconds


def _palm_anchors():
    """Return the 2016 SSD anchor centers of the 192x192 palm detector."""
    anchors = []
    for grid, per_cell in ((24, 2), (12, 6)):
        ys, xs = np.mgrid[0:grid, 0:grid]
        centers = np.stack([(xs.ravel() + 0.5) / grid, (ys.ravel() + 0.5) / grid], 1)
        anchors.append(np.repeat(centers, per_cell, axis=0))
    return np.concatenate(anchors)


def _off_center(crop, found, tolerance=0.1):
    """Tell whether ``found`` is off the center of ``crop`` by more than ``tolerance`` of its size."""
    return np.hypot(found[0] - crop[0], found[1] - crop[1]) > tolerance * crop[2]


def _hand_angle(base, tip):
    """Return the rotation that makes the ``base`` -> ``tip`` direction point up."""
    return normalize_angle(
        np.pi / 2 - np.arctan2(-(tip[1] - base[1]), tip[0] - base[0])
    )


class HandTracker:
    """Hand Tracker detecting hands and their 21 landmarks in camera frames."""

    def __init__(
        self,
        nb_hands=1,
        model_complexity=1,
        tracking=True,
        num_threads=1,
        presence_threshold=0.5,
        max_rate=None,
        background=False,
        num_hands=None,
    ):
        """Initialize the Hand Tracker.

        Models are downloaded once and cached, see ``REACHY_MINI_TOOLBOX_CACHE``.

        Args:
            nb_hands: Maximum number of hands to detect. Same as ``num_hands``,
                kept for backward compatibility.
            model_complexity: Kept for backward compatibility and ignored: the
                tracker always uses MediaPipe's lite hand models.
            tracking: Follow hands from one frame to the next instead of
                detecting them in every frame: steadier landmarks and much less
                CPU. Set to False when images are unrelated stills.
            num_threads: CPU threads for each model. 1 is the cheapest in
                total CPU. On a Raspberry Pi CM4 at the camera's 10 fps, 2 cuts
                the latency by about 10% for about 50% more CPU; more threads do
                not help. 0 uses all cores.
            presence_threshold: Minimum hand presence score of the landmark
                model, MediaPipe's ``min_hand_presence_confidence``. Below it,
                the hand is dropped.
            max_rate: Run the models at most this many times per second, and
                return the previous result in between.
            background: Run the models in a background thread on the latest
                frame given, so calls never wait for them and return the latest
                result (None until the first frame is processed). Call
                ``close()`` or use the tracker as a context manager to stop it.
            num_hands: Maximum number of hands to detect, MediaPipe's name for
                ``nb_hands``. When given, it is used instead of ``nb_hands``.

        """
        self.num_hands = nb_hands if num_hands is None else num_hands
        self.tracking = tracking
        self.presence_threshold = presence_threshold
        self._palm = make_session(
            get_model_path("palm_detection_lite_int8.onnx"), num_threads
        )
        self._hand = make_session(
            get_model_path("hand_landmark_lite_int8.onnx"), num_threads
        )
        self._anchors = _palm_anchors()
        self._tracked = []  # TrackedRect of each hand while tracking
        self._frames_since_detection = 0
        self._next_search = 0.0
        self._lost_until = 0.0  # end of the grace period after a loss
        self._scheduler = FrameScheduler(self._process, max_rate, background)

    @property
    def nb_hands(self):
        """Maximum number of hands to detect, the same as ``num_hands``."""
        return self.num_hands

    @nb_hands.setter
    def nb_hands(self, value):
        self.num_hands = value

    def close(self):
        """Stop the background thread, if any."""
        self._scheduler.close()

    def __enter__(self):
        """Return the tracker."""
        return self

    def __exit__(self, *exc):
        """Stop the background thread, if any."""
        self.close()

    def _detect_palms(self, img):
        """Return crop rects for the palms found in ``img``, most confident first."""
        h, w = img.shape[:2]
        scale = _PALM_INPUT_SIZE / max(h, w)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (_PALM_INPUT_SIZE - nw) // 2, (_PALM_INPUT_SIZE - nh) // 2
        padded = np.zeros((_PALM_INPUT_SIZE, _PALM_INPUT_SIZE, 3), np.uint8)
        padded[top : top + nh, left : left + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_AREA
        )
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        regressors, logits = self._palm.run(
            None, {"input_1": padded[None].astype(np.float32) / 255.0}
        )
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits[0, :, 0], -100, 100)))
        keep = np.flatnonzero(scores >= _PALM_SCORE)
        if len(keep) == 0:
            return []

        # Decode boxes and the 7 palm keypoints to image pixels.
        reg = regressors[0, keep] / _PALM_INPUT_SIZE
        anchors = self._anchors[keep]
        offset = np.array([left, top]) / _PALM_INPUT_SIZE
        to_pixels = _PALM_INPUT_SIZE / scale
        centers = (reg[:, :2] + anchors - offset) * to_pixels
        sizes = reg[:, 2:4] * to_pixels
        keypoints = (
            reg[:, 4:].reshape(-1, 7, 2) + anchors[:, None] - offset
        ) * to_pixels
        boxes = np.c_[centers - sizes / 2, sizes]
        selected = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores[keep].tolist(), _PALM_SCORE, _PALM_NMS
        )

        rects = []
        for i in np.ravel(selected):
            # Rotate so the wrist -> middle finger direction points up, then
            # enlarge the palm box to the whole hand, as MediaPipe does.
            angle = _hand_angle(keypoints[i, 0], keypoints[i, 2])
            width, height = sizes[i]
            shift = np.array(
                [0.5 * height * np.sin(angle), -0.5 * height * np.cos(angle)]
            )
            cx, cy = centers[i] + shift
            rects.append((cx, cy, max(width, height) * 2.6, angle))
        return rects

    def _landmarks(self, img, rect):
        """Run the landmark model on ``rect``: a ``_Hand`` and the presence score."""
        crop, to_image = crop_rect(img, rect, _LANDMARK_INPUT_SIZE)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        points, presence, handedness, world = self._hand.run(
            None, {"input_1": crop[None].astype(np.float32) / 255.0}
        )
        points = points.reshape(21, 3)
        xy = points[:, :2] @ to_image[:, :2].T + to_image[:, 2]
        z = points[:, 2] * (rect[2] / _LANDMARK_INPUT_SIZE) / _NORMALIZE_Z
        # World landmarks come in the crop's axes: rotate them as the image's,
        # as MediaPipe's WorldLandmarkProjectionCalculator does.
        world = world.reshape(21, 3).copy()
        world[:, :2] = world[:, :2] @ rotation(rect[3]).T
        hand = _Hand(np.c_[xy, z], float(np.ravel(handedness)[0]), world)
        return hand, float(np.ravel(presence)[0])

    @staticmethod
    def _rect_from_landmarks(points):
        """Return the crop rect of the next frame from this frame's landmarks."""
        xy = points[:, :2]
        middle = (
            (xy[INDEX_FINGER_MCP] + xy[RING_FINGER_MCP]) / 2 + xy[MIDDLE_FINGER_MCP]
        ) / 2
        angle = _hand_angle(xy[WRIST], middle)
        return rect_around(xy[_TRACKING_LANDMARKS], angle, 2.0, shift_y=-0.1)

    @staticmethod
    def _overlaps(rect, rects):
        """Tell whether ``rect`` is centered inside one of ``rects``."""
        return any(
            np.hypot(rect[0] - r[0], rect[1] - r[1]) < 0.5 * max(rect[2], r[2]) / 2
            for r in rects
        )

    def _hands_points(self, img):
        """Return a ``_Hand`` for each hand in ``img``."""
        now = time.monotonic()
        # (crop to run, its TrackedRect or None for a new hand)
        tracked = [(t.predict(now), t) for t in self._tracked] if self.tracking else []
        self._frames_since_detection += 1
        if self.tracking and not tracked and now < self._next_search:
            return []  # no hand in view: wait before running the palm detector again
        if not tracked or (
            len(tracked) < self.num_hands
            and self._frames_since_detection >= _REDETECT_EVERY
        ):
            self._frames_since_detection = 0
            if now >= self._lost_until:
                self._next_search = now + 1.0 / _SEARCH_RATE
            for rect in self._detect_palms(img):
                if len(tracked) >= self.num_hands:
                    break
                if not self._overlaps(rect, [r for r, _ in tracked]):
                    tracked.append((rect, None))

        hands, next_tracked = [], []
        for rect, previous in tracked:
            hand, presence = self._landmarks(img, rect)
            if presence < self.presence_threshold:
                continue
            next_rect = self._rect_from_landmarks(hand.points)
            if previous is not None and _off_center(rect, next_rect):
                # The landmarks are pulled toward the crop center when the hand
                # moved far since the last frame: run them once more on the
                # crop they give.
                refined, presence = self._landmarks(img, next_rect)
                if presence >= self.presence_threshold:
                    hand = refined
                    next_rect = self._rect_from_landmarks(hand.points)
            if self._overlaps(next_rect, [t.rect for t in next_tracked]):
                continue  # two crops converged on the same hand
            hands.append(hand)
            next_tracked.append(
                previous.follow(next_rect, now)
                if previous is not None
                else TrackedRect(next_rect, now)
            )

        if self.tracking and self._tracked and not hands:
            # Lost every tracked hand: look for hands again in this frame,
            # keeping the velocity of the first one so a moving hand is not
            # lost again right away.
            velocity = self._tracked[0].velocity
            self._tracked = []
            self._next_search = 0.0
            self._lost_until = now + _LOST_GRACE
            hands = self._hands_points(img)
            for t in self._tracked:
                t.velocity = velocity
            return hands
        self._tracked = next_tracked if self.tracking else []
        return hands

    def _process(self, img):
        """Run the models on one frame: a ``_Hand`` for each hand and the frame size, or None."""
        hands = self._hands_points(img)
        if not hands:
            return None
        h, w = img.shape[:2]
        return hands, w, h

    def get_hands_landmarks(self, img):
        """Get the 21 MediaPipe landmarks of each hand in the image.

        Coordinates are mirrored horizontally, like in ``get_hands_positions``:
        ``x`` and ``y`` are in [0, 1] in the mirrored image.

        Args:
            img: BGR image.

        Returns:
            A list with one list of 21 landmarks per hand, or None if no hand is
            detected. Index them with ``HandLandmark``; as with MediaPipe, they
            can also be read as ``landmarks.landmark[i]``.

        """
        result = self._scheduler(img)
        if result is None:
            return None
        hands, w, h = result[:3]
        mirrored = []
        for hand in hands:
            points = hand.points.copy()
            points[:, 0] = w - points[:, 0]
            mirrored.append(to_landmarks(points, w, h))
        return mirrored

    def get_hands_positions(self, img):
        """Get the positions of the hands in the image.

        Args:
            img: BGR image.

        Returns:
            A list of palm centers normalized to [-1, 1], or None if no hand is detected.

        """
        hands_landmarks = self.get_hands_landmarks(img)
        if hands_landmarks:
            palm_centers = []
            for landmarks in hands_landmarks:
                middle_finger_pip_landmark = landmarks[MIDDLE_FINGER_PIP]
                palm_center = np.array(
                    [middle_finger_pip_landmark.x, middle_finger_pip_landmark.y]
                )

                # Normalize the palm center to the range [-1, 1]
                # Flip the x-axis
                palm_center = [-(palm_center[0] - 0.5) * 2, (palm_center[1] - 0.5) * 2]
                palm_centers.append(palm_center)

            return palm_centers
        return None
