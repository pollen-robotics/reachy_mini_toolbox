"""Gesture Recognizer classifying hand gestures, like MediaPipe's GestureRecognizer.

Hands are tracked by ``HandTracker``. MediaPipe's gesture models then classify
each hand from its landmarks: an embedder turns the landmarks, the handedness
and the world landmarks into a 128-value vector, and the canned classifier maps
it to one of 8 gestures. Both are Google's original ``.tflite`` files from the
MediaPipe gesture recognizer, run with LiteRT, and cost well under a
millisecond per hand on a Raspberry Pi CM4.

``recognize`` returns a result shaped like MediaPipe's, so code written for
MediaPipe's ``GestureRecognizer`` reads it unchanged.
"""

from typing import List, NamedTuple

import numpy as np

from reachy_mini_toolbox.vision._models import get_model_path
from reachy_mini_toolbox.vision._onnx import (
    Landmark,
    LandmarkList,
    LiteRTModel,
    NormalizedLandmark,
    to_landmarks,
)
from reachy_mini_toolbox.vision.hand_tracker import HandTracker

# Labels of the canned classifier, in its output order (its labels.txt).
GESTURES = (
    "None",
    "Closed_Fist",
    "Open_Palm",
    "Pointing_Up",
    "Thumb_Down",
    "Thumb_Up",
    "Victory",
    "ILoveYou",
)
# Handedness labels of MediaPipe's hand model: index 0 is a right hand.
_HANDEDNESS = ("Right", "Left")


class Category(NamedTuple):
    """A classification, with the fields of MediaPipe's ``Category``."""

    index: int
    score: float
    display_name: str
    category_name: str


class GestureRecognizerResult(NamedTuple):
    """The hands in a frame, with the fields of MediaPipe's result.

    Each list has one entry per hand, in the same order. ``gestures`` and
    ``handedness`` hold the best category of each hand. ``hand_landmarks`` are
    normalized to [0, 1] in the image (not mirrored), and
    ``hand_world_landmarks`` are in meters around the hand's center.
    """

    gestures: List[List[Category]]
    handedness: List[List[Category]]
    hand_landmarks: List[List[NormalizedLandmark]]
    hand_world_landmarks: List[List[Landmark]]


def _normalize_object(points):
    """Move landmark 0 to the origin and scale the hand to a unit size, as MediaPipe does."""
    points = points - points[0]
    size = np.ptp(points[:, :2], axis=0).max() + 1e-5
    return points / size


class GestureRecognizer(HandTracker):
    """Gesture Recognizer classifying the gesture of each tracked hand."""

    def __init__(
        self,
        num_hands=1,
        tracking=True,
        num_threads=1,
        presence_threshold=0.5,
        max_rate=None,
        background=False,
    ):
        """Initialize the Gesture Recognizer.

        Models are downloaded once and cached, see ``REACHY_MINI_TOOLBOX_CACHE``.

        Args:
            num_hands: Maximum number of hands to recognize, as in MediaPipe.
            tracking: Follow hands from one frame to the next instead of
                detecting them in every frame. Set to False when images are
                unrelated stills.
            num_threads: CPU threads for each model, see ``HandTracker``.
            presence_threshold: Minimum hand presence score, MediaPipe's
                ``min_hand_presence_confidence``, see ``HandTracker``.
            max_rate: Run the models at most this many times per second, and
                return the previous result in between.
            background: Run the models in a background thread on the latest
                frame given, see ``HandTracker``.

        """
        super().__init__(
            num_hands=num_hands,
            tracking=tracking,
            num_threads=num_threads,
            presence_threshold=presence_threshold,
            max_rate=max_rate,
            background=background,
        )
        self._embedder = LiteRTModel(
            get_model_path("gesture_embedder.tflite"), num_threads
        )
        self._classifier = LiteRTModel(
            get_model_path("canned_gesture_classifier.tflite"), num_threads
        )

    def _gesture(self, hand, width, height):
        """Return the scores of the gestures of one hand, in ``GESTURES`` order."""
        # Normalized landmarks, with MediaPipe's aspect ratio correction: x and
        # y in the same unit, centered on the image.
        scale = max(width, height)
        points = hand.points / (scale, scale, width)
        points[:, :2] += (0.5 - width / (2 * scale), 0.5 - height / (2 * scale))
        (embedding,) = self._embedder(
            _normalize_object(points)[None].astype(np.float32),
            np.array([[hand.handedness]], np.float32),
            _normalize_object(hand.world)[None].astype(np.float32),
        )
        (scores,) = self._classifier(embedding)
        return scores[0]

    def _process(self, img):
        """Run the models on one frame: hands, frame size and gesture scores, or None."""
        result = super()._process(img)
        if result is None:
            return None
        hands, w, h = result
        return hands, w, h, [self._gesture(hand, w, h) for hand in hands]

    def recognize(self, img):
        """Recognize the gesture of each hand in a BGR camera frame.

        Args:
            img: BGR image, as ``reachy_mini.media.get_frame()`` returns it.

        Returns:
            A ``GestureRecognizerResult``, with empty lists if no hand is found.

        """
        result = self._scheduler(img)
        if result is None:
            return GestureRecognizerResult([], [], [], [])
        hands, w, h, scores = result
        gestures, handedness, landmarks, world = [], [], [], []
        for hand, hand_scores in zip(hands, scores):
            best = int(np.argmax(hand_scores))
            # MediaPipe leaves the index of gesture categories at -1.
            gestures.append(
                [Category(-1, float(hand_scores[best]), "", GESTURES[best])]
            )
            right = hand.handedness >= 0.5
            score = hand.handedness if right else 1.0 - hand.handedness
            label = _HANDEDNESS[0 if right else 1]
            handedness.append([Category(0 if right else 1, score, label, label)])
            landmarks.append(to_landmarks(hand.points, w, h))
            world.append(LandmarkList(Landmark(*p) for p in hand.world.tolist()))
        return GestureRecognizerResult(gestures, handedness, landmarks, world)

    def recognize_for_video(self, img, timestamp_ms=None):
        """Run ``recognize``: tracking already follows hands between frames.

        Kept for code written for MediaPipe's video mode; ``timestamp_ms`` is
        ignored.
        """
        return self.recognize(img)
