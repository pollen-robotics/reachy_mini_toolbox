# Models

All models are downloaded on first use from the Hugging Face Hub with `huggingface_hub`,
each pinned to a commit (see `../_models.py`), into the Hugging Face cache (see
`HF_HUB_CACHE`). Once cached, they load without the network.

| Model | Repository | License |
|---|---|---|
| MediaPipe face landmarks (lite) | `pollen-robotics/face_landmark_mediapipe_lite` | Apache-2.0 |
| YuNet face detector (dynamic-input export) | `pollen-robotics/face_detection_yunet_2026may` | MIT |
| MediaPipe palm detection (lite), int8 | `pollen-robotics/hand_tracking_mediapipe_lite_int8` | Apache-2.0 |
| MediaPipe hand landmarks (lite), int8 | `pollen-robotics/hand_tracking_mediapipe_lite_int8` | Apache-2.0 |

The two hand models are int8 versions of the OpenCV Zoo's ONNX conversions
(`opencv/palm_detection_mediapipe`, `opencv/handpose_estimation_mediapipe`), quantized by
Pollen Robotics with public calibration data only: about twice as fast on a Raspberry Pi
CM4, with nearly the same results. The model card on the Hub says how they were made and
how they compare with the float models, and the repository's `scripts/` rebuilds them.

`face_landmark.tflite` is MediaPipe's lite face landmark model (the 468-point face
mesh used by the legacy MediaPipe Face Mesh solution), unchanged, hosted on the Hub
because Google publishes it only at
https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite (SHA-256
`1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814`, Copyright Google
LLC). It runs with LiteRT (`ai-edge-litert`), about 1.6 times faster on a Raspberry Pi
CM4 than its ONNX conversion with onnxruntime, for the same landmarks. Input: float32
`[1, 192, 192, 3]`, RGB in [0, 1]. Outputs: `[1, 1, 1, 1404]`, 468 x (x, y, z) in input
pixels; `[1, 1, 1, 1]`, face presence logit.
