"""Frame timestamps for MediaPipe's VIDEO running mode."""

import time


class FrameClock:
    """Strictly increasing millisecond timestamps, as MediaPipe VIDEO mode requires."""

    def __init__(self):
        """Initialize the clock."""
        self._last = -1

    def next(self):
        """Return the timestamp of the next frame, in milliseconds."""
        now = time.monotonic_ns() // 1_000_000
        self._last = max(now, self._last + 1)
        return self._last
