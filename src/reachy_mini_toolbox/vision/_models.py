"""Locate the models used by the trackers, downloading them on first use."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

# Models fetched from the Hugging Face Hub, pinned by revision and checked by SHA-256.
_REMOTE_MODELS = {
    # MediaPipe's lite face landmark model (Apache-2.0), the legacy 468-point face
    # mesh, unchanged: Google publishes it only outside the Hub.
    "face_landmark.tflite": (
        "https://huggingface.co/pollen-robotics/face_landmark_mediapipe_lite/resolve/"
        "73b6a7f2a22104b14016a3c6ce804844a94b7611/face_landmark.tflite",
        "1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814",
    ),
    # MediaPipe's gesture embedder and canned classifier (Apache-2.0), unchanged:
    # Google publishes them only inside its gesture_recognizer.task.
    "gesture_embedder.tflite": (
        "https://huggingface.co/pollen-robotics/gesture_recognizer_mediapipe/resolve/"
        "cd0634d3ba7783b62581e7a03d9b2b6667a69ca6/gesture_embedder.tflite",
        "54abe78de1d1cd5e3cdaa0dab01db18e3ec7e09a76e7c3b5fa278572f7a60977",
    ),
    "canned_gesture_classifier.tflite": (
        "https://huggingface.co/pollen-robotics/gesture_recognizer_mediapipe/resolve/"
        "cd0634d3ba7783b62581e7a03d9b2b6667a69ca6/canned_gesture_classifier.tflite",
        "62a87ded76da05155f6a59c8babb4c537c138c25138b29450fb030e207a5c0e9",
    ),
    # YuNet face detector (MIT), dynamic-input export: the same file and revision
    # as reachy_mini's daemon-side face tracking.
    "face_detection_yunet_2026may.onnx": (
        "https://huggingface.co/pollen-robotics/face_detection_yunet_2026may/resolve/"
        "2b8e922362946a0db67e861bae0f77826980effd/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    # MediaPipe palm_detection_lite and hand_landmark_lite (Apache-2.0), from the
    # OpenCV Zoo's ONNX conversions, quantized to int8 by Pollen Robotics: see the
    # model card for how, and how they compare with the float models.
    "palm_detection_lite_int8.onnx": (
        "https://huggingface.co/pollen-robotics/hand_tracking_mediapipe_lite_int8/resolve/"
        "d1db1940f894e7fe840406a144e6e8d3528d823a/palm_detection_lite_int8.onnx",
        "74679a4a442e5fdf657a748e9e5e65b84218319ba0d76cfbec677c0c599b8ad4",
    ),
    "hand_landmark_lite_int8.onnx": (
        "https://huggingface.co/pollen-robotics/hand_tracking_mediapipe_lite_int8/resolve/"
        "d1db1940f894e7fe840406a144e6e8d3528d823a/hand_landmark_lite_int8.onnx",
        "056c8061be477421c85f8ef8d993809e03bd5b7b9c6fd0036ca5b30be6acab8e",
    ),
}


def _cache_dir() -> Path:
    """Return the directory where downloaded models are cached."""
    base = os.environ.get("REACHY_MINI_TOOLBOX_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache"),
        "reachy_mini_toolbox",
    )
    return Path(base)


def get_model_path(name: str) -> str:
    """Return a local path to the model ``name``, downloading it on first use."""
    if name not in _REMOTE_MODELS:
        raise ValueError(
            f"Unknown model {name!r}, expected one of {sorted(_REMOTE_MODELS)}"
        )

    url, sha256 = _REMOTE_MODELS[name]
    path = _cache_dir() / name
    # A cached file from another revision of the model is downloaded again.
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return str(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary file first so an interrupted download never
    # leaves a truncated model in the cache.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{name}.")
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(
            url, timeout=60
        ) as response:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch for {name} downloaded from {url}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return str(path)
