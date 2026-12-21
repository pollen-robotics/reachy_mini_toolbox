"""Reachy Mini Look At Head Tracking Example.

Uses a HeadFollower to have Reachy Mini follow the user's head movements.
"""

import cv2
from reachy_mini import ReachyMini

from reachy_mini_toolbox.vision import HeadFollower, HeadTracker

head_tracker = HeadTracker()

with ReachyMini() as reachy_mini:
    # Sending each position straight to look_at_image makes the head oscillate:
    # the follower aims from where the head was when the frame was taken.
    follower = HeadFollower(reachy_mini)
    try:
        while True:
            img = reachy_mini.media.get_frame()
            if img is not None:
                eye_center, roll = head_tracker.get_head_position(img)
                follower.look_at(eye_center, head_tracker.frame_time)
                if eye_center is not None:
                    h, w, _ = img.shape
                    cv2.circle(
                        img,
                        center=(
                            int((eye_center[0] + 1) / 2 * w),
                            int((eye_center[1] + 1) / 2 * h),
                        ),
                        radius=5,
                        color=(0, 255, 0),
                        thickness=2,
                    )

                cv2.imshow("image", img)

            cv2.waitKey(1)
    except KeyboardInterrupt:
        pass
