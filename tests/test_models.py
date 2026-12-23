"""Every model is a file of a Hugging Face Hub repository, pinned to a commit."""

import re

from reachy_mini_toolbox.vision import _models


def test_models_are_pinned_to_a_commit():
    """A full commit hash, not a branch, so a model never changes under an app."""
    for repo_id, revision in _models._HUB_MODELS.values():
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id)
        assert re.fullmatch(r"[0-9a-f]{40}", revision)
