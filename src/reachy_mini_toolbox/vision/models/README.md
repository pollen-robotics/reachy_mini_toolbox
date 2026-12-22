# Bundled model

`face_landmark.tflite` is MediaPipe's lite face landmark model (the 468-point face
mesh used by the legacy MediaPipe Face Mesh solution), unchanged. It runs with LiteRT
(`ai-edge-litert`), about 1.6 times faster on a Raspberry Pi CM4 than its ONNX conversion
with onnxruntime, for the same landmarks.

- Source: https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite
  (SHA-256 `1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814`)
- License: Apache License 2.0, Copyright Google LLC
  (https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE)
- Input: float32 `[1, 192, 192, 3]`, RGB in [0, 1].
- Outputs: `[1, 1, 1, 1404]`, 468 x (x, y, z) in input pixels; `[1, 1, 1, 1]`, face
  presence logit.

The other models are downloaded on first use from the Hugging Face Hub, pinned by
revision and checked by SHA-256 (see `../_models.py`):

| Model | Repository | License |
|---|---|---|
| YuNet face detector (dynamic-input export) | `pollen-robotics/face_detection_yunet_2026may` | MIT |
| MediaPipe palm detection (lite), int8 | `pollen-robotics/hand_tracking_mediapipe_lite_int8` | Apache-2.0 |
| MediaPipe hand landmarks (lite), int8 | `pollen-robotics/hand_tracking_mediapipe_lite_int8` | Apache-2.0 |

The two hand models are int8 versions of the OpenCV Zoo's ONNX conversions
(`opencv/palm_detection_mediapipe`, `opencv/handpose_estimation_mediapipe`), quantized by
Pollen Robotics with public calibration data only: about twice as fast on a Raspberry Pi
CM4, with nearly the same results. The model card on the Hub says how they were made and
how they compare with the float models, and the repository's `scripts/` rebuilds them.
