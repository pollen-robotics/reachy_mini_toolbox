"""Hand Tracker using MediaPipe to detect hand positions in images."""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from reachy_mini_toolbox.vision._clock import FrameClock
from reachy_mini_toolbox.vision._models import get_model_path

# Index of the middle finger PIP joint in the 21 MediaPipe hand landmarks.
MIDDLE_FINGER_PIP = 10


class HandTracker:
    """Hand Tracker using the MediaPipe Hand Landmarker to detect hand positions."""

    def __init__(self, nb_hands=1, model_complexity=1, model_path=None, tracking=True):
        """Initialize the Hand Tracker.

        Args:
            nb_hands: Maximum number of hands to detect.
            model_complexity: Kept for backward compatibility. The MediaPipe
                Tasks API ships a single hand model, so this is ignored.
            model_path: Optional path to a ``hand_landmarker.task`` file. By
                default the model is downloaded once and cached.
            tracking: Track hands across consecutive frames (MediaPipe VIDEO
                mode): steadier landmarks at the same CPU cost as detecting
                hands in every frame. Set to False when images are unrelated
                stills.

        """
        self._clock = FrameClock() if tracking else None
        self.hands = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=model_path
                    or get_model_path("hand_landmarker.task")
                ),
                running_mode=RunningMode.VIDEO if tracking else RunningMode.IMAGE,
                num_hands=nb_hands,
                min_hand_detection_confidence=0.5,
            )
        )

    def get_hands_landmarks(self, img):
        """Get the 21 MediaPipe landmarks of each hand in the image.

        The image is mirrored horizontally before detection, like in
        ``get_hands_positions``, so landmark coordinates are in [0, 1] in the
        mirrored image.

        Args:
            img: BGR image.

        Returns:
            A list with one list of 21 landmarks per hand, or None if no hand is
            detected.

        """
        img = cv2.flip(img, 1)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._clock is not None:
            results = self.hands.detect_for_video(image, self._clock.next())
        else:
            results = self.hands.detect(image)
        return results.hand_landmarks or None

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
