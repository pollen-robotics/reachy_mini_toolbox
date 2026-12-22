# Models

All models are downloaded on first use from the Hugging Face Hub with `huggingface_hub`,
each pinned to a commit (see `../_models.py`), into the Hugging Face cache (see
`HF_HUB_CACHE`). Once cached, they load without the network.

| Model | Repository | License |
|---|---|---|
| MediaPipe face landmarks (lite) | `pollen-robotics/face_landmark_mediapipe_lite` | Apache-2.0 |
| MediaPipe gesture embedder and classifier | `pollen-robotics/gesture_recognizer_mediapipe` | Apache-2.0 |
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

`gesture_embedder.tflite` and `canned_gesture_classifier.tflite` are the two gesture
models of MediaPipe's gesture recognizer, unchanged, hosted on the Hub because Google
publishes them only inside its `hand_gesture_recognizer.task`, itself inside
`gesture_recognizer.task` from https://huggingface.co/litert-community/MediaPipe-GestureRecognizer
(revision `cdc67a5`, SHA-256 `97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482`),
byte-identical to
https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task.
Copyright Google LLC; model card: `model_card_hand_gesture_classification_with_faireness_2022.pdf`
in that repository. They run with LiteRT.

- `gesture_embedder.tflite`: inputs `hand` `[1, 21, 3]`, `handedness` `[1, 1]`,
  `world_hand` `[1, 21, 3]`; output `[1, 128]`.
- `canned_gesture_classifier.tflite`: input `[1, 128]`; output `[1, 8]`, the probabilities
  of the gestures in its packed `labels.txt` (None, Closed_Fist, Open_Palm, Pointing_Up,
  Thumb_Down, Thumb_Up, Victory, ILoveYou).
