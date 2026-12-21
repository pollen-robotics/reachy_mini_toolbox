"""Turn Reachy Mini's head toward what a tracker sees, without oscillating."""

import collections
import time

import cv2
import numpy as np


def _blend(pose_a, pose_b, fraction):
    """Return the pose ``fraction`` of the way from ``pose_a`` to ``pose_b`` (4x4 matrices)."""
    rotation = pose_a[:3, :3].T @ pose_b[:3, :3]
    rotation_vector, _ = cv2.Rodrigues(rotation)
    partial, _ = cv2.Rodrigues(rotation_vector * fraction)
    pose = np.eye(4)
    pose[:3, :3] = pose_a[:3, :3] @ partial
    pose[:3, 3] = pose_a[:3, 3] + fraction * (pose_b[:3, 3] - pose_a[:3, 3])
    return pose


class HeadFollower:
    """Turn the head toward a face or hand seen by a ``HeadTracker`` or ``HandTracker``.

    Sending each position straight to ``look_at_image`` makes the head swing back
    and forth: the frame was taken before the head finished its last move, so the
    same correction is sent again, and the head overshoots. For each new result
    this follower instead

    - aims from where the head was when the frame was taken, not where it is now;
    - turns only ``proportional_gain`` of the way (a proportional controller),
      because a hand or face close to the camera moves in the image more than
      the head turns.

    Call ``look_at`` once per camera frame, with the tracker's position and its
    ``frame_time``::

        follower = HeadFollower(reachy_mini)
        while True:
            frame = reachy_mini.media.get_frame()
            position, _ = head_tracker.get_head_position(frame)
            follower.look_at(position, head_tracker.frame_time)
    """

    def __init__(self, reachy_mini, proportional_gain=0.7, camera_delay=0.05):
        """Follow with ``reachy_mini``, a connected ``ReachyMini``.

        Args:
            reachy_mini: The ``ReachyMini`` whose head moves.
            proportional_gain: Fraction of the way to the target the head turns
                for each new result, from where it was when the frame was taken.
                Higher is faster; 1 turns all the way, and oscillates when the
                face or hand is close to the camera. 0.7 was tuned on a Reachy
                Mini Wireless; lower it if a hand very close to the camera makes
                the head swing.
            camera_delay: Seconds between a frame being taken and the app getting
                it. 0.05 was tuned on a Reachy Mini Wireless (about 0.07 measured).

        """
        from reachy_mini.vision.look_at import look_at_image_pose

        self._look_at_image_pose = look_at_image_pose
        self.reachy_mini = reachy_mini
        self.proportional_gain = proportional_gain
        self.camera_delay = camera_delay
        self._poses = collections.deque()  # (time.monotonic(), head pose), last 2 s
        self._last_frame_time = None

    def _record_pose(self):
        now = time.monotonic()
        self._poses.append((now, self.reachy_mini.get_current_head_pose()))
        while self._poses[0][0] < now - 2.0:
            self._poses.popleft()

    def _pose_at(self, t):
        """Return the head pose at time ``t``, interpolated from the recorded poses."""
        poses = self._poses
        if t <= poses[0][0]:
            return poses[0][1]
        for (t0, pose0), (t1, pose1) in zip(poses, list(poses)[1:]):
            if t <= t1:
                return _blend(pose0, pose1, (t - t0) / (t1 - t0))
        return poses[-1][1]

    def look_at(self, position, frame_time):
        """Turn the head toward ``position`` if it is a new result.

        Args:
            position: The face or hand position in [-1, 1], as returned by
                ``HeadTracker.get_head_position`` or one hand of
                ``HandTracker.get_hands_positions``; None if nothing is seen.
            frame_time: The tracker's ``frame_time``.

        Returns:
            True if the head was given a new target.

        """
        self._record_pose()
        if (
            position is None
            or frame_time is None
            or frame_time == self._last_frame_time
        ):
            return False
        self._last_frame_time = frame_time

        camera = self.reachy_mini.media.camera
        width, height = camera.resolution
        # A hand partly out of view can be just outside the image.
        u = min(max((position[0] + 1) / 2 * width, 1), width - 1)
        v = min(max((position[1] + 1) / 2 * height, 1), height - 1)
        head = self._pose_at(frame_time - self.camera_delay)
        target = self._look_at_image_pose(
            u, v, camera.K, camera.D, head, self.reachy_mini.T_head_cam
        )
        self.reachy_mini.set_target(head=_blend(head, target, self.proportional_gain))
        return True
