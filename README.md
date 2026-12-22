# Reachy Mini Toolbox

## Installation

```bash
pip install -e .
```

### Install sub tools

```bash
pip install -e .[vision]
```

## Vision

Trackers for camera frames, light enough for the Reachy Mini Wireless. They keep
MediaPipe's interfaces without depending on it.

| Tracker | Returns | Main calls | MediaPipe equivalent |
|---|---|---|---|
| `HeadTracker` | The eye center and head roll of one face, or its 468 landmarks | `get_head_position(img)`, `get_face_landmarks(img)` | Face Mesh |
| `HandTracker` | Palm centers, or 21 landmarks per hand | `get_hands_positions(img)`, `get_hands_landmarks(img)` | Hands |
| `GestureRecognizer` | The gesture of each hand | `recognize(img)` | GestureRecognizer |
| `PoseLandmarker` | 33 body landmarks per person | `detect(img)` | PoseLandmarker |

```python
from reachy_mini_toolbox.vision import HeadTracker

tracker = HeadTracker()
eye_center, roll = tracker.get_head_position(frame)  # a BGR frame from the camera
```

- The models are downloaded from the Hugging Face Hub on first use, then cached. See
  [the models](src/reachy_mini_toolbox/vision/models/README.md).
- The face tracker, the gesture recognizer and the pose landmarker need LiteRT, which has no wheels for Python < 3.11 or Intel Macs.

## Examples

You need to have the `reachy_mini` package installed in the same venv to run the examples.
