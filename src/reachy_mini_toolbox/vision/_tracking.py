"""Detect-then-track loop shared by the face, hand and pose trackers."""

import time

import numpy as np

from reachy_mini_toolbox.vision._utils import TrackedRect, normalize_angle

_LOST_GRACE = 0.5  # seconds


def _off_center(crop, found):
    """Tell whether ``found`` is off the center of ``crop`` by more than 10% of its size."""
    return np.hypot(found[0] - crop[0], found[1] - crop[1]) > 0.1 * crop[2]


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
        and abs(normalize_angle(b[3] - a[3])) < hold
    )


class RoiTracker:
    """Track up to ``max_objects`` objects: detect them, then follow them with their landmarks.

    Subclasses set ``max_objects``, ``tracking`` and ``presence_threshold``, call
    ``_init_tracking()``, and implement ``_detect(img)`` (crop rects, most confident
    first), ``_landmarks(img, rect)`` (object and presence score) and
    ``_next_rect(found)``.

    While fewer objects than ``max_objects`` are tracked, the detector runs on
    every call, or at most ``search_rate`` times per second if set, except for
    ``_LOST_GRACE`` seconds after a loss.
    ``refine_detections`` reruns the landmarks on a new object's own crop.
    ``roi_hold`` keeps the last crop while it changes by less than this fraction.
    """

    search_rate = None
    refine_detections = False
    roi_hold = 0.0

    def _init_tracking(self):
        """Reset the tracking state."""
        self._tracked = []  # TrackedRect of each object while tracking
        self._next_search = 0.0
        self._lost_until = 0.0  # end of the grace period after a loss

    def _track(self, img):
        """Return the objects found in ``img``, tracked ones first."""
        now = time.monotonic()
        objects, next_tracked = [], []
        velocity = (0.0, 0.0)  # given to objects found again after a loss

        def add(rect, previous):
            """Run the landmark model on ``rect``; tell whether an object is there."""
            found, presence = self._landmarks(img, rect)
            if presence < self.presence_threshold:
                return False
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
            if not _overlaps(next_rect, [t.rect for t in next_tracked]):
                objects.append(found)  # else two crops converged on one object
                next_tracked.append(
                    previous.follow(next_rect, now)
                    if previous is not None
                    else TrackedRect(next_rect, now, velocity)
                )
            return True

        for previous in self._tracked:
            if not add(previous.predict(now), previous):
                velocity = previous.velocity
                self._next_search = 0.0
                self._lost_until = now + _LOST_GRACE

        throttled = self.tracking and self.search_rate is not None
        if len(next_tracked) < self.max_objects and not (
            throttled and now < self._next_search
        ):
            if throttled and now >= self._lost_until:
                self._next_search = now + 1.0 / self.search_rate
            for rect in self._detect(img):
                if len(next_tracked) >= self.max_objects:
                    break
                if not _overlaps(rect, [t.rect for t in next_tracked]):
                    add(rect, None)

        self._tracked = next_tracked if self.tracking else []
        return objects
