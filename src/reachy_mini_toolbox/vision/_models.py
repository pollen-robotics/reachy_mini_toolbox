"""Download and cache the MediaPipe Tasks model files used by the trackers."""

import os
import tempfile
import urllib.request
from pathlib import Path

_MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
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
    if name not in _MODEL_URLS:
        raise ValueError(f"Unknown model {name!r}, expected one of {list(_MODEL_URLS)}")

    path = _cache_dir() / name
    if path.is_file():
        return str(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary file first so an interrupted download never
    # leaves a truncated model in the cache.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{name}.")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(
            _MODEL_URLS[name], timeout=60
        ) as response:
            while chunk := response.read(1 << 20):
                f.write(chunk)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return str(path)
