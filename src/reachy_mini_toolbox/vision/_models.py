"""Locate the models used by the trackers, downloading them on first use."""

try:
    from huggingface_hub import hf_hub_download
except ImportError as e:
    raise ImportError(
        "The vision tools need huggingface_hub. Install them using "
        "'pip install reachy_mini_toolbox[vision]'."
    ) from e

# (repository, file, commit). Provenance in models/README.md.
_HUB_MODELS = {
    "face_landmark.tflite": (
        "pollen-robotics/face_landmark_mediapipe_lite",
        "face_landmark.tflite",
        "73b6a7f2a22104b14016a3c6ce804844a94b7611",
    ),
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
    # Keep in sync with the reachy_mini daemon's face tracking.
    "face_detection_yunet_2026may.onnx": (
        "pollen-robotics/face_detection_yunet_2026may",
        "face_detection_yunet_2026may.onnx",
        "2b8e922362946a0db67e861bae0f77826980effd",
    ),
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
    return hf_hub_download(repo_id, filename, revision=revision, token=False)
