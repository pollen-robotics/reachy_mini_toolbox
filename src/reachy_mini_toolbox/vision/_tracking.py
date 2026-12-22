"""Detect-then-track loop shared by the face, hand and pose trackers.

A detector finds objects (faces, hands, people) and gives a crop rect for each. The
landmark model then runs on each crop, and while an object stays in view, the
crop of the next frame comes from its landmarks: the detector only runs when
objects are missing.
"""

import time

import numpy as np

from reachy_mini_toolbox.vision._utils import TrackedRect

_REDETECT_EVERY = 10  # frames
_SEARCH_RATE = 2.0
_LOST_GRACE = 0.5  # seconds


def _off_center(crop, found, tolerance=0.1):
    """Tell whether ``found`` is off the center of ``crop`` by more than ``tolerance`` of its size."""
    return np.hypot(found[0] - crop[0], found[1] - crop[1]) > tolerance * crop[2]


def _overlaps(rect, rects):
    """Tell whether ``rect`` is centered inside one of ``rects``."""
    return any(
        np.hypot(rect[0] - r[0], rect[1] - r[1]) < 0.5 * max(rect[2], r[2]) / 2
        for r in rects
    )


def _close(a, b, hold):
    """Tell whether rect ``b`` differs from ``a`` by less than ``hold`` of its size (or radians)."""
    return (
        np.hypot(b[0] - a[0], b[1] - a[1]) < hold * a[2]
        and abs(b[2] / a[2] - 1) < hold
        and abs(np.angle(np.exp(1j * (b[3] - a[3])))) < hold
    )


class RoiTracker:
    """Track up to ``max_objects`` objects, given the three methods below.

    Subclasses set ``max_objects``, ``tracking`` and ``presence_threshold``,
    call ``_init_tracking()``, and implement:

    - ``_detect(img)``: crop rects ``(cx, cy, side, angle)`` of the objects
      found, most confident first;
    - ``_landmarks(img, rect)``: the object found in the crop and its presence
      score;
    - ``_next_rect(found)``: the crop rect of the next frame for that object.

    ``refine_detections`` runs the landmark model a second time on a new
    object, on the crop given by its first landmarks, for detectors whose crop
    is too coarse.

    ``roi_hold`` keeps the crop of the last frame while the new one differs by
    less than this fraction of its size (and this many radians): landmarks
    then stay steady on a still object, instead of moving with each small
    change of the crop.
    """

    refine_detections = False
    roi_hold = 0.0

    def _init_tracking(self):
        """Reset the tracking state."""
        self._tracked = []  # TrackedRect of each object while tracking
        self._frames_since_detection = 0
        self._next_search = 0.0
        self._lost_until = 0.0  # end of the grace period after a loss

    def _track(self, img):
        """Return the objects found in ``img``, tracked ones first."""
        now = time.monotonic()
        tracked = [(t.predict(now), t) for t in self._tracked] if self.tracking else []
        self._frames_since_detection += 1
        if self.tracking and not tracked and now < self._next_search:
            return []  # nothing in view: wait before running the detector again
        if not tracked or (
            len(tracked) < self.max_objects
            and self._frames_since_detection >= _REDETECT_EVERY
        ):
            self._frames_since_detection = 0
            if now >= self._lost_until:
                self._next_search = now + 1.0 / _SEARCH_RATE
            for rect in self._detect(img):
                if len(tracked) >= self.max_objects:
                    break
                if not _overlaps(rect, [r for r, _ in tracked]):
                    tracked.append((rect, None))

        objects, next_tracked = [], []
        for rect, previous in tracked:
            found, presence = self._landmarks(img, rect)
            if presence < self.presence_threshold:
                continue
            next_rect = self._next_rect(found)
            if (
                self.refine_detections
                if previous is None
                else _off_center(rect, next_rect)
            ):
                # Landmarks are biased toward the crop center after a fast move.
                refined, presence = self._landmarks(img, next_rect)
                if presence >= self.presence_threshold:
                    found = refined
                    next_rect = self._next_rect(found)
            if previous is not None and _close(rect, next_rect, self.roi_hold):
                next_rect = rect
            if _overlaps(next_rect, [t.rect for t in next_tracked]):
                continue  # two crops converged on the same object
            objects.append(found)
            next_tracked.append(
                previous.follow(next_rect, now)
                if previous is not None
                else TrackedRect(next_rect, now)
            )

        if self.tracking and self._tracked and not objects:
            velocity = self._tracked[0].velocity
            self._tracked = []
            self._next_search = 0.0
            self._lost_until = now + _LOST_GRACE
            objects = self._track(img)
            for t in self._tracked:
                t.velocity = velocity
            return objects
        self._tracked = next_tracked if self.tracking else []
        return objects
