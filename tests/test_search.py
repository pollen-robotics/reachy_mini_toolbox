"""Every call looks for new objects, unless ``search_rate`` throttles the detector."""

from types import SimpleNamespace

import numpy as np
import pytest

from reachy_mini_toolbox.vision import (
    _tracking,
    hand_tracker,
    head_tracker,
    pose_landmarker,
)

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
    monkeypatch.setattr(_tracking.time, "monotonic", clock)
    return clock


def _fake_models(tracker, monkeypatch):
    """Replace the models: an object is found wherever the frame holds one."""
    calls = []

    def detect(img):
        calls.append(1)
        return [RECT] if img.max() else []

    monkeypatch.setattr(tracker, "_detect", detect)
    monkeypatch.setattr(
        tracker,
        "_landmarks",
        lambda img, rect: (SimpleNamespace(points=None), float(img.max())),
    )
    monkeypatch.setattr(tracker, "_next_rect", lambda found: RECT)
    return calls


def _hand_tracker(monkeypatch, **kwargs):
    monkeypatch.setattr(hand_tracker, "get_model_path", lambda name: name)
    monkeypatch.setattr(hand_tracker, "make_session", lambda path, threads: None)
    tracker = hand_tracker.HandTracker(**kwargs)
    return tracker, _fake_models(tracker, monkeypatch)


def _head_tracker(monkeypatch, **kwargs):
    monkeypatch.setattr(head_tracker, "get_model_path", lambda name: name)
    monkeypatch.setattr(head_tracker, "make_session", lambda path, threads: None)
    monkeypatch.setattr(head_tracker, "LiteRTModel", lambda path, threads: None)
    tracker = head_tracker.HeadTracker(**kwargs)
    return tracker, _fake_models(tracker, monkeypatch)


def _pose_landmarker(monkeypatch, **kwargs):
    monkeypatch.setattr(pose_landmarker, "get_model_path", lambda name: name)
    monkeypatch.setattr(pose_landmarker, "LiteRTModel", lambda path, threads: None)
    tracker = pose_landmarker.PoseLandmarker(**kwargs)
    return tracker, _fake_models(tracker, monkeypatch)


TRACKERS = [_hand_tracker, _head_tracker, _pose_landmarker]


def _found(tracker, img):
    """Tell whether the tracker finds an object in ``img``."""
    return len(tracker._track(img)) > 0


@pytest.mark.parametrize("make", TRACKERS)
def test_every_call_looks_by_default(make, monkeypatch, clock):
    """As before, an object is found in the first frame it is in."""
    tracker, calls = make(monkeypatch)
    assert not _found(tracker, EMPTY)
    assert _found(tracker, OBJECT)
    assert not _found(tracker, EMPTY)
    assert _found(tracker, OBJECT)
    assert _found(tracker, OBJECT)  # tracked: no detector run
    assert len(calls) == 4


@pytest.mark.parametrize("make", TRACKERS)
def test_search_rate_throttles_the_detector(make, monkeypatch, clock):
    """With ``search_rate``, the detector waits ``1 / search_rate`` s between runs."""
    tracker, calls = make(monkeypatch, search_rate=2.0)
    assert not _found(tracker, EMPTY)
    assert not _found(tracker, OBJECT)  # not searched yet
    clock.now += 0.5
    assert _found(tracker, OBJECT)
    assert len(calls) == 2
