"""Every call looks for new objects, unless ``search_rate`` throttles the detector."""

from types import SimpleNamespace

import numpy as np
import pytest

from reachy_mini_toolbox.vision import hand_tracker, head_tracker

RECT = (100.0, 100.0, 50.0, 0.0)
EMPTY = np.zeros((4, 4, 3), np.uint8)
OBJECT = np.ones((4, 4, 3), np.uint8)  # an object is in view in this frame


class _Clock:
    """A clock that only moves when the test moves it."""

    now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    """Replace the trackers' clock with one the test moves."""
    clock = _Clock()
    monkeypatch.setattr(hand_tracker.time, "monotonic", clock)
    return clock


def _fake_models(tracker, monkeypatch, detect):
    """Replace the models: an object is found wherever the frame holds one."""
    calls = []

    def fake_detect(img):
        calls.append(1)
        return detect(img)

    monkeypatch.setattr(tracker, detect.__name__, fake_detect)
    monkeypatch.setattr(
        tracker,
        "_landmarks",
        lambda img, rect: (SimpleNamespace(points=None), float(img.max())),
    )
    monkeypatch.setattr(tracker, "_rect_from_landmarks", lambda points: RECT)
    return calls


def _hand_tracker(monkeypatch, **kwargs):
    monkeypatch.setattr(hand_tracker, "get_model_path", lambda name: name)
    monkeypatch.setattr(hand_tracker, "make_session", lambda path, threads: None)
    tracker = hand_tracker.HandTracker(**kwargs)

    def _detect_palms(img):
        return [RECT] if img.max() else []

    return tracker, _fake_models(tracker, monkeypatch, _detect_palms)


def _head_tracker(monkeypatch, **kwargs):
    monkeypatch.setattr(head_tracker, "get_model_path", lambda name: name)
    monkeypatch.setattr(head_tracker, "make_session", lambda path, threads: None)
    monkeypatch.setattr(head_tracker, "LiteRTModel", lambda path, threads: None)
    tracker = head_tracker.HeadTracker(**kwargs)

    def _detect(img):
        return RECT if img.max() else None

    return tracker, _fake_models(tracker, monkeypatch, _detect)


@pytest.mark.parametrize("make", [_hand_tracker, _head_tracker])
def test_every_call_looks_by_default(make, monkeypatch, clock):
    """As before, an object is found in the first frame it is in."""
    tracker, calls = make(monkeypatch)
    assert tracker._process(EMPTY) is None
    assert tracker._process(OBJECT) is not None
    assert tracker._process(EMPTY) is None
    assert tracker._process(OBJECT) is not None
    assert tracker._process(OBJECT) is not None  # tracked: no detector run
    assert len(calls) == 4


@pytest.mark.parametrize("make", [_hand_tracker, _head_tracker])
def test_search_rate_throttles_the_detector(make, monkeypatch, clock):
    """With ``search_rate``, the detector waits ``1 / search_rate`` s between runs."""
    tracker, calls = make(monkeypatch, search_rate=2.0)
    assert tracker._process(EMPTY) is None
    assert tracker._process(OBJECT) is None  # not searched yet
    clock.now += 0.5
    assert tracker._process(OBJECT) is not None
    assert len(calls) == 2
