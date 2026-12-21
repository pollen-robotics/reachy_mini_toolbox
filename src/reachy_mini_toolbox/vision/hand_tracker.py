"""Hand Tracker detecting hands and their 21 landmarks in camera frames.

This is the MediaPipe hand pipeline with its lite models: a palm detector
finds hands, then the hand landmark model runs on a crop rotated so the hand
points up. While a hand stays in view, the crop of the next frame comes from
the current landmarks, so the palm detector only runs when hands are missing.
Both models run on the CPU with onnxruntime and OpenCV.
"""

import numpy as np

from reachy_mini_toolbox.vision._models import get_model_path
from reachy_mini_toolbox.vision._onnx import (
    crop_rect,
    cv2,
    make_session,
    normalize_angle,
    rect_around,
    to_landmarks,
)

# Indices in the 21 MediaPipe hand landmarks.
WRIST = 0
INDEX_FINGER_MCP = 5
MIDDLE_FINGER_MCP = 9
MIDDLE_FINGER_PIP = 10
RING_FINGER_MCP = 13

_PALM_INPUT_SIZE = 192
_LANDMARK_INPUT_SIZE = 224
_PALM_SCORE = 0.5
_PALM_NMS = 0.3
# Landmarks used to place the crop of the next frame (MediaPipe's partial hand).
_TRACKING_LANDMARKS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]
# While fewer hands than ``nb_hands`` are tracked, look for new ones this often.
_REDETECT_EVERY = 10


def _palm_anchors():
    """Return the 2016 SSD anchor centers of the 192x192 palm detector."""
    anchors = []
    for grid, per_cell in ((24, 2), (12, 6)):
        ys, xs = np.mgrid[0:grid, 0:grid]
        centers = np.stack([(xs.ravel() + 0.5) / grid, (ys.ravel() + 0.5) / grid], 1)
        anchors.append(np.repeat(centers, per_cell, axis=0))
    return np.concatenate(anchors)


def _hand_angle(base, tip):
    """Return the rotation that makes the ``base`` -> ``tip`` direction point up."""
    return normalize_angle(
        np.pi / 2 - np.arctan2(-(tip[1] - base[1]), tip[0] - base[0])
    )


class HandTracker:
    """Hand Tracker detecting hands and their 21 landmarks in camera frames."""

    def __init__(self, nb_hands=1, model_complexity=1, tracking=True, num_threads=1):
        """Initialize the Hand Tracker.

        Models are downloaded once and cached, see ``REACHY_MINI_TOOLBOX_CACHE``.

        Args:
            nb_hands: Maximum number of hands to detect.
            model_complexity: Kept for backward compatibility and ignored: the
                tracker always uses MediaPipe's lite hand models.
            tracking: Follow hands from one frame to the next instead of
                detecting them in every frame: steadier landmarks and much less
                CPU. Set to False when images are unrelated stills.
            num_threads: CPU threads for each model. 1 is the cheapest in total
                CPU; 0 uses all cores for lower latency.

        """
        self.nb_hands = nb_hands
        self.tracking = tracking
        self.presence_threshold = 0.5
        self._palm = make_session(
            get_model_path("palm_detection_mediapipe_2023feb.onnx"), num_threads
        )
        self._hand = make_session(
            get_model_path("handpose_estimation_mediapipe_2023feb.onnx"), num_threads
        )
        self._anchors = _palm_anchors()
        self._rects = []  # crops of the next frame while tracking
        self._frames_since_detection = 0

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
        """Run the landmark model on ``rect``: (21, 3) pixel points and presence score."""
        crop, to_image = crop_rect(img, rect, _LANDMARK_INPUT_SIZE)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        points, presence, _, _ = self._hand.run(
            None, {"input_1": crop[None].astype(np.float32) / 255.0}
        )
        points = points.reshape(21, 3)
        xy = points[:, :2] @ to_image[:, :2].T + to_image[:, 2]
        z = points[:, 2] * (rect[2] / _LANDMARK_INPUT_SIZE)
        return np.c_[xy, z], float(np.ravel(presence)[0])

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
        """Return the (21, 3) pixel landmarks of each hand in ``img``."""
        rects = list(self._rects) if self.tracking else []
        self._frames_since_detection += 1
        if not rects or (
            len(rects) < self.nb_hands
            and self._frames_since_detection >= _REDETECT_EVERY
        ):
            self._frames_since_detection = 0
            for rect in self._detect_palms(img):
                if len(rects) >= self.nb_hands:
                    break
                if not self._overlaps(rect, rects):
                    rects.append(rect)

        hands, next_rects = [], []
        for rect in rects:
            points, presence = self._landmarks(img, rect)
            if presence < self.presence_threshold:
                continue
            next_rect = self._rect_from_landmarks(points)
            if self._overlaps(next_rect, next_rects):
                continue  # two crops converged on the same hand
            hands.append(points)
            next_rects.append(next_rect)

        if self.tracking and self._rects and not hands:
            # Lost every tracked hand: look for hands again in this frame.
            self._rects = []
            return self._hands_points(img)
        self._rects = next_rects if self.tracking else []
        return hands

    def get_hands_landmarks(self, img):
        """Get the 21 MediaPipe landmarks of each hand in the image.

        Coordinates are mirrored horizontally, like in ``get_hands_positions``:
        ``x`` and ``y`` are in [0, 1] in the mirrored image.

        Args:
            img: BGR image.

        Returns:
            A list with one list of 21 landmarks per hand, or None if no hand is
            detected.

        """
        hands = self._hands_points(img)
        if not hands:
            return None
        h, w = img.shape[:2]
        mirrored = []
        for points in hands:
            points = points.copy()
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
