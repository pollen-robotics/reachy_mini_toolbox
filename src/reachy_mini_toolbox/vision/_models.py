"""Locate the models used by the trackers, downloading them on first use."""

try:
    from huggingface_hub import hf_hub_download
except ImportError as e:
    raise ImportError(
        "The vision tools need huggingface_hub. Install them using "
        "'pip install reachy_mini_toolbox[vision]'."
    ) from e

# Models on the Hugging Face Hub: (repository, file, commit). A commit is fixed,
# so each model is always the same file. They are downloaded once into the
# Hugging Face cache (see HF_HUB_CACHE), and read from it without the network.
_HUB_MODELS = {
    # MediaPipe's lite face landmark model (Apache-2.0), the legacy 468-point face
    # mesh, unchanged: Google publishes it only outside the Hub.
    "face_landmark.tflite": (
        "pollen-robotics/face_landmark_mediapipe_lite",
        "face_landmark.tflite",
        "73b6a7f2a22104b14016a3c6ce804844a94b7611",
    ),
    # MediaPipe's gesture embedder and canned classifier (Apache-2.0), unchanged:
    # Google publishes them only inside its gesture_recognizer.task.
    "gesture_embedder.tflite": (
        "pollen-robotics/gesture_recognizer_mediapipe",
        "gesture_embedder.tflite",
        "cd0634d3ba7783b62581e7a03d9b2b6667a69ca6",
    ),
    "canned_gesture_classifier.tflite": (
        "pollen-robotics/gesture_recognizer_mediapipe",
        "canned_gesture_classifier.tflite",
        "cd0634d3ba7783b62581e7a03d9b2b6667a69ca6",
    ),
    # YuNet face detector (MIT), dynamic-input export: the same file and revision
    # as reachy_mini's daemon-side face tracking.
    "face_detection_yunet_2026may.onnx": (
        "pollen-robotics/face_detection_yunet_2026may",
        "face_detection_yunet_2026may.onnx",
        "2b8e922362946a0db67e861bae0f77826980effd",
    ),
    # MediaPipe palm_detection_lite and hand_landmark_lite (Apache-2.0), from the
    # OpenCV Zoo's ONNX conversions, quantized to int8 by Pollen Robotics: see the
    # model card for how, and how they compare with the float models.
    "palm_detection_lite_int8.onnx": (
        "pollen-robotics/hand_tracking_mediapipe_lite_int8",
        "palm_detection_lite_int8.onnx",
        "d1db1940f894e7fe840406a144e6e8d3528d823a",
    ),
    "hand_landmark_lite_int8.onnx": (
        "pollen-robotics/hand_tracking_mediapipe_lite_int8",
        "hand_landmark_lite_int8.onnx",
        "d1db1940f894e7fe840406a144e6e8d3528d823a",
    ),
    # MediaPipe's pose landmarker lite (Apache-2.0): Google's pose detector,
    # unchanged, and its landmark model without the segmentation branch, by Pollen
    # Robotics: the same landmarks, in less time. Google publishes them only
    # inside its pose_landmarker_lite.task; the model card says how the landmark
    # model was made.
    "pose_detector.tflite": (
        "pollen-robotics/pose_landmarker_lite_noseg",
        "pose_detector.tflite",
        "9b095c4d1b77f5b9673be12e1d65d05399e21ce1",
    ),
    "pose_landmarks_detector_lite_noseg.tflite": (
        "pollen-robotics/pose_landmarker_lite_noseg",
        "pose_landmarks_detector_lite_noseg.tflite",
        "9b095c4d1b77f5b9673be12e1d65d05399e21ce1",
    ),
}


def get_model_path(name: str) -> str:
    """Return a local path to the model ``name``, downloading it on first use."""
    if name not in _HUB_MODELS:
        raise ValueError(
            f"Unknown model {name!r}, expected one of {sorted(_HUB_MODELS)}"
        )
    repo_id, filename, revision = _HUB_MODELS[name]
    return hf_hub_download(repo_id, filename, revision=revision)
