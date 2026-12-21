"""Run a tracker at a capped rate, in the caller's thread or in a background thread."""

import threading
import time


class FrameScheduler:
    """Decide when a tracker runs its models, and keep its latest result.

    ``process(frame)`` runs the models on one frame. Calling the scheduler with
    a frame returns the latest result:

    - by default, ``process`` runs on every frame;
    - with ``max_rate``, it runs at most ``max_rate`` times per second, and the
      calls in between return the previous result;
    - with ``background``, it runs in a thread on the latest frame given, and
      calls return immediately with the latest result (``None`` until the
      first frame is processed). The thread processes as often as the models
      allow, or ``max_rate`` times per second.

    ``frame_time`` is the ``time.monotonic()`` at which the frame behind the
    result last returned was given, or ``None`` before the first result. It only
    changes when the models ran on a new frame.
    """

    def __init__(self, process, max_rate=None, background=False):
        """Schedule ``process``, see the class documentation."""
        if max_rate is not None and max_rate <= 0:
            raise ValueError("max_rate must be positive")
        self._process = process
        self._period = 1.0 / max_rate if max_rate else 0.0
        self._due = 0.0
        self._latest = (None, None)  # (result, frame_time), replaced as one
        self.frame_time = None
        self._error = None
        self._thread = None
        if background:
            self._condition = threading.Condition()
            self._frame = None
            self._frame_time = None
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
                # Next run one period later, without catching up on a long delay.
                self._due = max(self._due + self._period, now - self._period / 2)
                self._latest = (self._process(frame), now)
            result, self.frame_time = self._latest
            return result

        with self._condition:
            if self._error is not None:
                raise RuntimeError(
                    "The tracker's background thread failed"
                ) from self._error
            if self._closed:
                raise RuntimeError("The tracker was closed")
            if self._wanted:
                # Copy, so the caller can reuse or draw on its frame.
                self._frame = frame.copy()
                self._frame_time = time.monotonic()
                self._wanted = False
                self._condition.notify()
        result, self.frame_time = self._latest
        return result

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
                frame_time = self._frame_time
            now = time.monotonic()
            # Runs are due every period, without catching up on a long delay.
            self._due = max(self._due + self._period, now - self._period / 2)
            try:
                self._latest = (self._process(frame), frame_time)
            except Exception as e:  # reported to the caller on its next call
                with self._condition:
                    self._error = e
                return
            # Ask for the next frame when the next run is due.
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
