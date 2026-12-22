"""Every model is a file of a Hugging Face Hub repository, pinned to a commit."""

import re

import pytest

from reachy_mini_toolbox.vision import _models


def test_models_are_pinned_to_a_commit():
    """A full commit hash, not a branch, so a model never changes under an app."""
    for repo_id, filename, revision in _models._HUB_MODELS.values():
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id)
        assert filename
        assert re.fullmatch(r"[0-9a-f]{40}", revision)


def test_download_arguments(monkeypatch):
    """get_model_path asks huggingface_hub for the pinned file."""
    calls = []
    monkeypatch.setattr(
        _models, "hf_hub_download", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    _models.get_model_path("face_landmark.tflite")
    repo_id, filename, revision = _models._HUB_MODELS["face_landmark.tflite"]
    assert calls == [((repo_id, filename), {"revision": revision, "token": False})]


def test_unknown_model():
    """An unknown name lists the known ones."""
    with pytest.raises(ValueError, match="face_landmark.tflite"):
        _models.get_model_path("nope.onnx")
