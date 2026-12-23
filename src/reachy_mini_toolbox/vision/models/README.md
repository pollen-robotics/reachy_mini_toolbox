# Models

Each model is a file of a Hugging Face Hub repository, pinned to a commit in
`../_models.py`. It is downloaded on first use into the Hugging Face cache, then loads
without the network.

| Tracker | Model | Repository | Runtime | License |
|---|---|---|---|---|
| Face | YuNet face detector | [`pollen-robotics/face_detection_yunet_2026may`](https://huggingface.co/pollen-robotics/face_detection_yunet_2026may) | onnxruntime | MIT |
| Face | MediaPipe face landmarks (lite) | [`pollen-robotics/face_landmark_mediapipe_lite`](https://huggingface.co/pollen-robotics/face_landmark_mediapipe_lite) | LiteRT | Apache-2.0 |
| Hands | MediaPipe palm detector (lite), int8 | [`pollen-robotics/hand_tracking_mediapipe_lite_int8`](https://huggingface.co/pollen-robotics/hand_tracking_mediapipe_lite_int8) | onnxruntime | Apache-2.0 |
| Hands | MediaPipe hand landmarks (lite), int8 | [`pollen-robotics/hand_tracking_mediapipe_lite_int8`](https://huggingface.co/pollen-robotics/hand_tracking_mediapipe_lite_int8) | onnxruntime | Apache-2.0 |
| Gestures | MediaPipe gesture embedder and classifier | [`pollen-robotics/gesture_recognizer_mediapipe`](https://huggingface.co/pollen-robotics/gesture_recognizer_mediapipe) | LiteRT | Apache-2.0 |
| Pose | MediaPipe pose detector and landmarks (lite) | [`pollen-robotics/pose_landmarker_lite_noseg`](https://huggingface.co/pollen-robotics/pose_landmarker_lite_noseg) | LiteRT | Apache-2.0 |

- **YuNet:** the face detector of the reachy_mini daemon's face tracking, same file and commit.
- **Face landmarks:** Google's model, unchanged; Google publishes it only on its own storage.
- **Hands:** int8 versions of the OpenCV Zoo's ONNX conversions, quantized by Pollen Robotics with
  public calibration data only. About twice as fast on a Raspberry Pi CM4, with nearly the same results.
- **Gestures:** Google's models, unchanged; Google publishes them only inside its `gesture_recognizer.task`.
- **Pose:** Google's models from its `pose_landmarker_lite.task`. The landmark model has its
  segmentation output removed, with no weight changed.

Each repository's model card gives the details.
