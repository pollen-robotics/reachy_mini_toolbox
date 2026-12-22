"""The number of hands can be given as ``nb_hands`` or MediaPipe's ``num_hands``."""

import pytest

from reachy_mini_toolbox.vision import hand_tracker


@pytest.fixture(autouse=True)
def _no_models(monkeypatch):
    monkeypatch.setattr(hand_tracker, "get_model_path", lambda name: name)
    monkeypatch.setattr(hand_tracker, "make_session", lambda path, threads: None)


@pytest.mark.parametrize(
    "args, kwargs, expected",
    [
        ((), {}, 1),
        ((2,), {}, 2),  # positional, as in the original toolbox
        ((), {"nb_hands": 2}, 2),
        ((), {"num_hands": 2}, 2),
        ((), {"nb_hands": 3, "num_hands": 2}, 2),
    ],
)
def test_number_of_hands(args, kwargs, expected):
    """Either name sets the maximum; ``num_hands`` wins when both are given."""
    tracker = hand_tracker.HandTracker(*args, **kwargs)
    assert tracker.num_hands == tracker.nb_hands == expected


def test_nb_hands_attribute_sets_num_hands():
    """Setting the old attribute still changes the maximum."""
    tracker = hand_tracker.HandTracker()
    tracker.nb_hands = 2
    assert tracker.num_hands == 2


def test_presence_threshold():
    """The presence threshold is an argument, 0.5 by default as in MediaPipe."""
    assert hand_tracker.HandTracker().presence_threshold == 0.5
    tracker = hand_tracker.HandTracker(presence_threshold=0.7)
    assert tracker.presence_threshold == 0.7
