"""Locate the ONNX models used by the trackers, downloading them on first use."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

_MODELS_DIR = Path(__file__).parent / "models"

# Models fetched from the Hugging Face Hub, pinned by revision and checked by SHA-256.
_REMOTE_MODELS = {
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
        "0c4cec6083d72e47926bf64d9fbfad40da9b5fe4/palm_detection_lite_int8.onnx",
        "ea15ca98489709ed235fe875bc2633a4ddfc097fa3b09e9736d9b7fd3baacabb",
    ),
    "hand_landmark_lite_int8.onnx": (
        "https://huggingface.co/pollen-robotics/hand_tracking_mediapipe_lite_int8/resolve/"
        "0c4cec6083d72e47926bf64d9fbfad40da9b5fe4/hand_landmark_lite_int8.onnx",
        "056c8061be477421c85f8ef8d993809e03bd5b7b9c6fd0036ca5b30be6acab8e",
    ),
}

# Models shipped inside the package (see models/README.md).
_BUNDLED_MODELS = {"face_landmark.onnx"}


def _cache_dir() -> Path:
    """Return the directory where downloaded models are cached."""
    base = os.environ.get("REACHY_MINI_TOOLBOX_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache"),
        "reachy_mini_toolbox",
    )
    return Path(base)


def get_model_path(name: str) -> str:
    """Return a local path to the model ``name``, downloading it on first use."""
    if name in _BUNDLED_MODELS:
        return str(_MODELS_DIR / name)
    if name not in _REMOTE_MODELS:
        raise ValueError(
            f"Unknown model {name!r}, expected one of "
            f"{sorted(_BUNDLED_MODELS | set(_REMOTE_MODELS))}"
        )

    path = _cache_dir() / name
    if path.is_file():
        return str(path)

    url, sha256 = _REMOTE_MODELS[name]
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
