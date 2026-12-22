"""Shared helpers of the trackers: landmarks, model runtimes, rotated crops and tracked rects."""

from typing import NamedTuple, Optional

import numpy as np

try:
    import cv2
    import onnxruntime as ort
except ImportError as e:
    raise ImportError(
        "The vision tools need onnxruntime and OpenCV. Install them using "
        "'pip install reachy_mini_toolbox[vision]'."
    ) from e


class Landmark(NamedTuple):
    """One landmark with MediaPipe's fields, in meters in the world.

    ``visibility`` and ``presence`` are None when the model does not give them.
    """

    x: float
    y: float
    z: float
    visibility: Optional[float] = None
    presence: Optional[float] = None


class NormalizedLandmark(Landmark):
    """A ``Landmark`` in the image: ``x`` and ``y`` in [0, 1], ``z`` in the scale of ``x``."""

    __slots__ = ()


class LandmarkList(list):
    """A list of landmarks, also readable as MediaPipe's ``landmarks.landmark[i]``.

    ``image_size`` is the (width, height) of the frame, in pixels.
    """

    @property
    def landmark(self):
        """Return the list itself, like MediaPipe's ``NormalizedLandmarkList.landmark``."""
        return self


def make_session(path, num_threads=1):
    """Create a CPU onnxruntime session.

    ``num_threads=1`` is the cheapest in total CPU. ``0`` lets onnxruntime use
    all cores.
    """
    options = ort.SessionOptions()
    if num_threads:
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


class LiteRTModel:
    """A TFLite model run with LiteRT: called with its inputs, returns its outputs."""

    def __init__(self, path, num_threads=1):
        """Load the model at ``path`` with ``num_threads`` CPU threads (0 for all cores)."""
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as e:
            raise ImportError(
                "The face tracker, the gesture recognizer and the pose landmarker "
                "need LiteRT, which has "
                "wheels for Python 3.11+ on Linux, Windows and Apple silicon Macs. "
                "Install it using 'pip install reachy_mini_toolbox[vision]'."
            ) from e

        self._interpreter = Interpreter(
            model_path=path, num_threads=num_threads or None
        )
        self._interpreter.allocate_tensors()
        self._inputs = [d["index"] for d in self._interpreter.get_input_details()]
        details = self._interpreter.get_output_details()
        self._outputs = [o["index"] for o in details]
        self.output_shapes = [tuple(o["shape"]) for o in details]

    def __call__(self, *inputs):
        """Run the model on ``inputs``, one array per model input."""
        for index, x in zip(self._inputs, inputs):
            self._interpreter.set_tensor(index, x)
        self._interpreter.invoke()
        return [self._interpreter.get_tensor(i) for i in self._outputs]


def normalize_angle(angle):
    """Wrap an angle in radians to [-pi, pi)."""
    return angle - 2 * np.pi * np.floor((angle + np.pi) / (2 * np.pi))


def rotation(angle):
    """Return the 2D rotation matrix of ``angle`` radians (image axes, y down)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def upright_angle(start, end):
    """Return the rotation that makes the ``start`` -> ``end`` direction point up, as MediaPipe does."""
    return normalize_angle(
        np.pi / 2 - np.arctan2(-(end[1] - start[1]), end[0] - start[0])
    )


def sigmoid(x):
    """Return the logistic function of ``x``."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def model_input(image, signed=False):
    """Return a BGR image as a batch of one RGB float32 image in [0, 1], or [-1, 1] if ``signed``."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[None].astype(np.float32)
    return (rgb - 127.5) / 127.5 if signed else rgb / 255.0


def crop_rect(image, rect, size, replicate=False):
    """Crop a rotated square from ``image`` into a ``size`` x ``size`` image.

    ``rect`` is ``(cx, cy, side, angle)`` in pixels and radians: the crop's x
    axis points along ``angle`` in the image. Outside the image, the crop is
    black, or repeats the image's edge pixels if ``replicate``. Returns the
    crop and the 2x3 affine transform mapping crop pixels back to image pixels.
    """
    cx, cy, side, angle = rect
    to_image = np.empty((2, 3))
    to_image[:, :2] = rotation(angle) * (side / size)
    to_image[:, 2] = (cx, cy) - to_image[:, :2] @ (size / 2, size / 2)
    crop = cv2.warpAffine(
        image,
        cv2.invertAffineTransform(to_image),
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE if replicate else cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return crop, to_image


def rect_around(points, angle, scale, shift_y=0.0):
    """Return the square ``rect`` around ``points``, aligned with ``angle``.

    The box is enlarged ``scale`` times and moved by ``shift_y`` times its
    height along its own y axis, like MediaPipe's rect transformations.
    """
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    local = (points - center) @ rotation(angle)  # points in the rect's frame
    lo, hi = local.min(axis=0), local.max(axis=0)
    width, height = hi - lo
    center = center + rotation(angle) @ ((lo + hi) / 2 + (0.0, shift_y * height))
    return (center[0], center[1], max(width, height) * scale, angle)


def to_landmarks(points, width, height):
    """Convert (N, 3) pixel points to a ``LandmarkList`` of ``NormalizedLandmark``."""
    landmarks = LandmarkList(
        NormalizedLandmark(x / width, y / height, z / width) for x, y, z in points
    )
    landmarks.image_size = (width, height)
    return landmarks


_MAX_PREDICTION = 0.5  # seconds


class TrackedRect:
    """A tracked crop rect, moved along its last velocity so a moving object stays in it."""

    def __init__(self, rect, time, velocity=(0.0, 0.0)):
        """Track ``rect`` (as placed at ``time``, in seconds) with ``velocity`` (px/s)."""
        self.rect = rect
        self.time = time
        self.velocity = np.asarray(velocity, float)

    def predict(self, time):
        """Return the rect moved to where it should be at ``time``."""
        dt = min(max(time - self.time, 0.0), _MAX_PREDICTION)
        cx, cy, side, angle = self.rect
        vx, vy = self.velocity * dt
        return (cx + vx, cy + vy, side, angle)

    def follow(self, rect, time):
        """Return the tracked rect for ``rect`` found at ``time``, updating the velocity."""
        dt = time - self.time
        velocity = np.zeros(2)
        if 0 < dt <= _MAX_PREDICTION:
            velocity = (np.array(rect[:2]) - self.rect[:2]) / dt
        return TrackedRect(rect, time, velocity)
