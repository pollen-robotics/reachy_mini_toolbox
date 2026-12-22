"""Head Tracker estimating the eye center and head roll from face landmarks.

A face is found with the YuNet face detector, then the MediaPipe face landmark
model (the lite 468-point face mesh) refines it on a crop rotated so the eyes
are level. While the face stays in view, the crop of the next frame comes from
the current landmarks, as in MediaPipe, so the detector only runs when the face
is lost. YuNet runs with onnxruntime and the landmark model with LiteRT, both on
the CPU.
"""

import time

import numpy as np

from reachy_mini_toolbox.vision._models import get_model_path
from reachy_mini_toolbox.vision._onnx import (
    LiteRTModel,
    TrackedRect,
    crop_rect,
    cv2,
    make_session,
    rect_around,
    to_landmarks,
)
from reachy_mini_toolbox.vision._scheduler import FrameScheduler

# Outer eye corners in the MediaPipe face mesh landmarks.
LEFT_EYE = 33
RIGHT_EYE = 263

_LANDMARK_INPUT_SIZE = 192
# YuNet runs on a copy of the frame downscaled to this width. On a 1280x720
# Reachy Mini frame, 640 finds faces up to about 3.5 m away, 320 up to about 2 m.
_DETECTION_WIDTH = 640
# While no face is tracked, YuNet runs at most this many times per second: an
# empty view then costs about a third of a CM4 core, and a face that comes into
# view is found within half a second.
_SEARCH_RATE = 2.0
# For this long after losing a tracked face or hand, the detector runs on every
# frame, to catch it again quickly if it only moved fast or was hidden briefly.
_LOST_GRACE = 0.5  # seconds
_DETECTION_SCORE = 0.6
_YUNET_STRIDES = (8, 16, 32)
_FACE_SCALE = 1.5  # crop size relative to the face, as in MediaPipe


def _off_center(crop, found, tolerance=0.1):
    """Tell whether the face ``found`` is off the center of ``crop`` by more than ``tolerance`` of its size."""
    return np.hypot(found[0] - crop[0], found[1] - crop[1]) > tolerance * crop[2]


def _landmark(face_landmarks, index):
    """Return one landmark from either a landmark list or a legacy landmark proto."""
    if hasattr(face_landmarks, "landmark"):
        return face_landmarks.landmark[index]
    return face_landmarks[index]


def _roll(left_eye, right_eye, width, height):
    """Return the angle of the eye line, in pixels, from eyes in [-1, 1] image coordinates.

    Image coordinates are scaled differently along x and y on a non-square
    frame: measuring in them would overstate the roll (33 degrees for a real
    20 on a 16:9 frame).
    """
    return np.arctan2(
        (right_eye[1] - left_eye[1]) * height, (right_eye[0] - left_eye[0]) * width
    )


class HeadTracker:
    """Head Tracker estimating the eye center and head roll from face landmarks."""

    def __init__(
        self,
        tracking=True,
        num_threads=2,
        presence_threshold=0.5,
        max_rate=None,
        background=False,
    ):
        """Initialize the Head Tracker.

        Models are downloaded once and cached, see ``REACHY_MINI_TOOLBOX_CACHE``.

        Args:
            tracking: Follow the face from one frame to the next instead of
                detecting it in every frame: steadier landmarks, fewer lost
                faces and less CPU. Set to False when images are unrelated
                stills.
            num_threads: CPU threads for each model. On a Raspberry Pi CM4, 2
                cuts the latency by about a quarter for a few % more CPU; more
                threads do not help. 0 uses all cores.
            presence_threshold: Minimum face presence score of the landmark
                model, MediaPipe's ``min_face_presence_confidence``. Below it,
                the face is considered lost.
            max_rate: Run the models at most this many times per second, and
                return the previous result in between. Head motion is smooth
                enough for 10 to 15 runs per second, at a third to a half of
                the CPU of every 30 fps frame.
            background: Run the models in a background thread on the latest
                frame given, so calls never wait for them and return the latest
                result (None until the first frame is processed). Call
                ``close()`` or use the tracker as a context manager to stop it.

        """
        self.tracking = tracking
        self.presence_threshold = presence_threshold
        self._detector = make_session(
            get_model_path("face_detection_yunet_2026may.onnx"), num_threads
        )
        # The face landmark model runs about 1.6 times faster with LiteRT than
        # its ONNX conversion with onnxruntime on the CM4, for the same output.
        self._run_landmarks = LiteRTModel(
            get_model_path("face_landmark.tflite"), num_threads
        )
        self._next_search = 0.0
        self._lost_until = 0.0  # end of the grace period after a loss
        self._tracked = None  # TrackedRect of the face while tracking
        self._scheduler = FrameScheduler(self._process, max_rate, background)

    def close(self):
        """Stop the background thread, if any."""
        self._scheduler.close()

    def __enter__(self):
        """Return the tracker."""
        return self

    def __exit__(self, *exc):
        """Stop the background thread, if any."""
        self.close()

    def _detect(self, img):
        """Return the crop rect of the most confident face found by YuNet, or None."""
        h, w = img.shape[:2]
        scale = _DETECTION_WIDTH / w
        nh = max(1, round(h * scale))
        # YuNet needs both sides to be multiples of its largest stride: pad.
        padded = np.zeros((-(-nh // 32) * 32, _DETECTION_WIDTH, 3), np.float32)
        padded[:nh] = cv2.resize(
            img, (_DETECTION_WIDTH, nh), interpolation=cv2.INTER_AREA
        )
        outputs = dict(
            zip(
                (o.name for o in self._detector.get_outputs()),
                self._detector.run(None, {"input": padded.transpose(2, 0, 1)[None]}),
            )
        )

        best_score, best = _DETECTION_SCORE, None
        for stride in _YUNET_STRIDES:
            # The score is the geometric mean of the class and objectness heads.
            score = np.sqrt(
                np.clip(outputs[f"cls_{stride}"][0, :, 0], 0, 1)
                * np.clip(outputs[f"obj_{stride}"][0, :, 0], 0, 1)
            )
            i = int(np.argmax(score))
            if score[i] >= best_score:
                cols = _DETECTION_WIDTH // stride
                cell = np.array([i % cols, i // cols], np.float32)
                box = outputs[f"bbox_{stride}"][0, i]
                eyes = outputs[f"kps_{stride}"][0, i, :4].reshape(2, 2)
                best_score = score[i]
                best = (
                    (cell + box[:2]) * stride,  # box center
                    np.exp(box[2:]) * stride,  # box size
                    (cell + eyes) * stride,  # eye in the image left, then right
                )
        if best is None:
            return None
        center, size, eyes = (v / scale for v in best)
        angle = np.arctan2(eyes[1, 1] - eyes[0, 1], eyes[1, 0] - eyes[0, 0])
        return (center[0], center[1], size.max() * _FACE_SCALE, angle)

    def _landmarks(self, img, rect):
        """Run the landmark model on ``rect``: (468, 3) pixel points and presence score."""
        crop, to_image = crop_rect(img, rect, _LANDMARK_INPUT_SIZE)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        points, presence = self._run_landmarks(crop[None].astype(np.float32) / 255.0)
        points = points.reshape(-1, 3)
        xy = points[:, :2] @ to_image[:, :2].T + to_image[:, 2]
        z = points[:, 2] * (rect[2] / _LANDMARK_INPUT_SIZE)
        presence = 1.0 / (1.0 + np.exp(-float(np.ravel(presence)[0])))
        return np.c_[xy, z], presence

    @staticmethod
    def _rect_from_landmarks(points):
        """Return the crop rect around face landmarks, rotated so the eyes are level."""
        eyes = points[RIGHT_EYE, :2] - points[LEFT_EYE, :2]
        angle = np.arctan2(eyes[1], eyes[0])
        return rect_around(points[:, :2], angle, _FACE_SCALE)

    def _face_points(self, img, velocity=(0.0, 0.0)):
        """Return the (468, 3) pixel landmarks of the tracked face, or None."""
        now = time.monotonic()
        previous = self._tracked
        tracked = self.tracking and previous is not None
        if tracked:
            rect = previous.predict(now)
        elif self.tracking and now < self._next_search:
            return None  # no face in view: wait before running YuNet again
        else:
            if now >= self._lost_until:
                self._next_search = now + 1.0 / _SEARCH_RATE
            rect = self._detect(img)
        self._tracked = None
        if rect is None:
            return None
        points, presence = self._landmarks(img, rect)
        if presence < self.presence_threshold:
            # Lost the tracked face: look for it again in this frame, keeping
            # its velocity so a moving face is not lost again right away.
            if not tracked:
                return None
            self._next_search = 0.0
            self._lost_until = now + _LOST_GRACE
            return self._face_points(img, previous.velocity)
        rect_found = self._rect_from_landmarks(points)
        if not tracked or _off_center(rect, rect_found):
            # The detector's crop is coarse (its eye keypoints underestimate the
            # head roll), and the landmarks are pulled toward the crop center when
            # the face moved far since the last frame: run the landmarks once more
            # on the crop they give.
            refined, presence = self._landmarks(img, rect_found)
            if presence >= self.presence_threshold:
                points = refined
        if self.tracking:
            rect = self._rect_from_landmarks(points)
            self._tracked = (
                previous.follow(rect, now)
                if tracked
                else TrackedRect(rect, now, velocity)
            )
        return points

    def _process(self, img):
        """Run the models on one frame: (468, 3) pixel landmarks and frame size, or None."""
        points = self._face_points(img)
        if points is None:
            return None
        h, w = img.shape[:2]
        return points, w, h

    def get_face_landmarks(self, img):
        """Return the 468 landmarks of the face in a BGR camera frame, or None.

        Each landmark has ``x`` and ``y`` normalized to [0, 1] in the image,
        with the MediaPipe face mesh numbering. As with MediaPipe, they can also
        be read as ``face_landmarks.landmark[i]``.
        """
        result = self._scheduler(img)
        if result is None:
            return None
        points, w, h = result
        return to_landmarks(points, w, h)

    def _eyes(self, img):
        """Return the outer eye corners in [-1, 1] image coordinates and the frame size, or None.

        Reads the two eye corners straight from the model output, without
        building the 468 landmark objects of ``get_face_landmarks``.
        """
        result = self._scheduler(img)
        if result is None:
            return None
        points, w, h = result
        size = np.array((w, h))
        left_eye = points[LEFT_EYE, :2] / size * 2 - 1
        right_eye = points[RIGHT_EYE, :2] / size * 2 - 1
        return left_eye, right_eye, w, h

    def get_eyes(self, img):
        """Get the coordinates of the eyes from the image."""
        eyes = self._eyes(img)
        if eyes is not None:
            return eyes[:2]

        return None, None

    def get_eyes_from_landmarks(self, face_landmarks):
        """Get the coordinates of the eyes from face landmarks."""
        left = _landmark(face_landmarks, LEFT_EYE)
        left_eye = np.array((left.x, left.y)) * 2 - 1

        right = _landmark(face_landmarks, RIGHT_EYE)
        right_eye = np.array((right.x, right.y)) * 2 - 1
        return left_eye, right_eye

    def get_eye_center(self, face_landmarks):
        """Get the center of the eyes from face landmarks."""
        left_eye, right_eye = self.get_eyes_from_landmarks(face_landmarks)
        eye_center = np.mean([left_eye, right_eye], axis=0)
        return eye_center

    def get_roll(self, face_landmarks):
        """Calculate the roll of the head based on eye positions.

        The angle is measured in pixels, so it is the true head roll whatever
        the shape of the frame. Landmarks without a frame size (MediaPipe's)
        are taken as from a square frame.
        """
        left_eye, right_eye = self.get_eyes_from_landmarks(face_landmarks)
        width, height = getattr(face_landmarks, "image_size", (1, 1))
        return _roll(left_eye, right_eye, width, height)

    def get_head_position(self, img):
        """Get the head position and roll from the image."""
        eyes = self._eyes(img)
        if eyes is not None:
            left_eye, right_eye, width, height = eyes
            eye_center = np.mean([left_eye, right_eye], axis=0)  # [-1, 1] [-1, 1]
            roll = _roll(left_eye, right_eye, width, height)

            return eye_center, roll

        return None, None
