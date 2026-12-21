"""Head Tracker using the MediaPipe Face Landmarker to estimate head pose."""

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker,
        FaceLandmarkerOptions,
        RunningMode,
    )
except ImportError as e:
    raise ImportError(
        "mediapipe is not installed. Install it using "
        "'pip install reachy_mini_toolbox[vision]'."
    ) from e

import numpy as np

from reachy_mini_toolbox.vision._clock import FrameClock
from reachy_mini_toolbox.vision._models import get_model_path

# Outer eye corners in the 478 MediaPipe face landmarks.
LEFT_EYE = 33
RIGHT_EYE = 263


def _landmark(face_landmarks, index):
    """Return one landmark from either a landmark list or a legacy landmark proto."""
    if hasattr(face_landmarks, "landmark"):
        return face_landmarks.landmark[index]
    return face_landmarks[index]


class HeadTracker:
    """Head Tracker using the MediaPipe Face Landmarker to estimate head pose."""

    def __init__(self, model_path=None, tracking=True):
        """Initialize the Head Tracker.

        Args:
            model_path: Optional path to a ``face_landmarker.task`` file. By
                default the model is downloaded once and cached.
            tracking: Track the face across consecutive frames (MediaPipe VIDEO
                mode): steadier landmarks, fewer lost faces and less CPU than
                detecting the face in every frame. Set to False when images are
                unrelated stills.

        """
        self._clock = FrameClock() if tracking else None
        self.face_mesh = FaceLandmarker.create_from_options(
            FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=model_path
                    or get_model_path("face_landmarker.task")
                ),
                running_mode=RunningMode.VIDEO if tracking else RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.05,
                min_tracking_confidence=0.5,
            )
        )

    def get_face_landmarks(self, img):
        """Return the 478 landmarks of the first detected face in an RGB image, or None."""
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(img, dtype=np.uint8),
        )
        if self._clock is not None:
            results = self.face_mesh.detect_for_video(image, self._clock.next())
        else:
            results = self.face_mesh.detect(image)
        if results.face_landmarks:
            return results.face_landmarks[0]
        return None

    def get_eyes(self, img):
        """Get the coordinates of the eyes from the image."""
        face_landmarks = self.get_face_landmarks(img)
        if face_landmarks is not None:
            return self.get_eyes_from_landmarks(face_landmarks)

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
        """Calculate the roll of the head based on eye positions."""
        left_eye, right_eye = self.get_eyes_from_landmarks(face_landmarks)
        roll = np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])

        return roll

    def get_head_position(self, img):
        """Get the head position and roll from the image."""
        face_landmarks = self.get_face_landmarks(img)
        if face_landmarks is not None:
            eye_center = self.get_eye_center(face_landmarks)  # [-1, 1] [-1, 1]
            roll = self.get_roll(face_landmarks)

            return eye_center, roll

        return None, None
