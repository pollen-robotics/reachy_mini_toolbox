"""Run a tracker at a capped rate, in the caller's thread or in a background thread."""

import threading
import time


class FrameScheduler:
    """Run ``process(frame)`` and return its latest result.

    It runs on every call by default, at most ``max_rate`` times per second, or with
    ``background`` in a thread on the latest frame (calls then never wait).
    """

    def __init__(self, process, max_rate=None, background=False):
        """Schedule ``process``, see the class documentation."""
        if max_rate is not None and max_rate <= 0:
            raise ValueError("max_rate must be positive")
        self._process = process
        self._period = 1.0 / max_rate if max_rate else 0.0
        self._due = 0.0
        self._result = None
        self._error = None
        self._thread = None
        if background:
            self._condition = threading.Condition()
            self._frame = None
            self._wanted = True
            self._closed = False
            self._thread = threading.Thread(
                target=self._run, name="reachy_mini_toolbox tracker", daemon=True
            )
            self._thread.start()

    def __call__(self, frame):
        """Give the latest camera frame and return the latest result."""
        if self._thread is None:
            now = time.monotonic()
            if now >= self._due:
                self._due = max(self._due + self._period, now - self._period / 2)
                self._result = self._process(frame)
            return self._result

        with self._condition:
            if self._error is not None:
                raise RuntimeError(
                    "The tracker's background thread failed"
                ) from self._error
            if self._closed:
                raise RuntimeError("The tracker was closed")
            if self._wanted:
                # Copy: the caller may reuse or draw on its frame.
                self._frame = frame.copy()
                self._wanted = False
                self._condition.notify()
        return self._result

    def _run(self):
        """Process the latest frame whenever the next run is due."""
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed or self._frame is not None
                )
                if self._closed:
                    return
                frame, self._frame = self._frame, None
            now = time.monotonic()
            self._due = max(self._due + self._period, now - self._period / 2)
            try:
                self._result = self._process(frame)
            except Exception as e:  # reported to the caller on its next call
                with self._condition:
                    self._error = e
                return
            delay = self._due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            with self._condition:
                self._wanted = True

    def close(self):
        """Stop the background thread, if any."""
        if self._thread is not None:
            with self._condition:
                self._closed = True
                self._condition.notify()
            self._thread.join()
