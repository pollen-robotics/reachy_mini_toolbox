# Bundled models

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

`gesture_embedder.tflite` and `canned_gesture_classifier.tflite` are the two gesture
models of MediaPipe's gesture recognizer, unchanged. They run with LiteRT.

- Source: `gesture_recognizer.task` from
  https://huggingface.co/litert-community/MediaPipe-GestureRecognizer (revision `cdc67a5`,
  SHA-256 `97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482`), byte-identical to
  https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task.
  The two files are taken from its `hand_gesture_recognizer.task`.
- License: Apache License 2.0, Copyright Google LLC. Model card:
  `model_card_hand_gesture_classification_with_faireness_2022.pdf` in the same repository.
- `gesture_embedder.tflite` (SHA-256 `54abe78de1d1cd5e3cdaa0dab01db18e3ec7e09a76e7c3b5fa278572f7a60977`):
  inputs `hand` `[1, 21, 3]`, `handedness` `[1, 1]`, `world_hand` `[1, 21, 3]`; output `[1, 128]`.
- `canned_gesture_classifier.tflite` (SHA-256 `62a87ded76da05155f6a59c8babb4c537c138c25138b29450fb030e207a5c0e9`):
  input `[1, 128]`; output `[1, 8]`, the probabilities of the gestures in its packed `labels.txt`
  (None, Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou).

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

## Downloaded pose models

The pose landmarker downloads two models on first use. Both run with LiteRT.

- **Pose detector:** `pose_detector.tflite`, taken unchanged out of Google's
  `pose_landmarker_lite.task` (BlazePose GHUM Lite) from
  https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite (revision `105f65f`,
  SHA-256 `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`), byte-identical to
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task.
  SHA-256 `46837eb883e6ec75b52c5f5ff6a9b78bd35e66c13f95e8c3566c582d146cb1d9`. Input
  `[1, 224, 224, 3]` RGB in [-1, 1]; outputs 2254 boxes `[1, 2254, 12]` (box and 4 keypoints) and
  their scores `[1, 2254, 1]`.
- **Pose landmarks:** `pose_landmarks_detector_lite_noseg.tflite` from
  https://huggingface.co/pollen-robotics/pose_landmarker_lite_noseg (revision `3c4539b`, SHA-256
  `540706e4398777bc907a0c1bee3b777725de310ccfff59c8aa51f1c8b5ec2db7`): the landmark model of the
  same task, with its segmentation branch removed by Pollen Robotics. No weights changed, and its
  other outputs are identical to the original's. The model card gives the script that rebuilds it.
  Input `[1, 256, 256, 3]` RGB in [0, 1]; outputs 39 landmarks `[1, 195]` (x, y, z, visibility and
  presence logits), the pose presence `[1, 1]`, a heatmap `[1, 64, 64, 39]` and world landmarks
  `[1, 117]`.
- License: Apache License 2.0, Copyright Google LLC. Google's model card: `Model Card BlazePose GHUM
  3D.pdf` in the litert-community repository.
