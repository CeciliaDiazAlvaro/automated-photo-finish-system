
import cv2
import numpy as np


class RunnerIdentifier:

    def __init__(self):

        # HSV range for vivid pink clothing
        self.pink_lower = np.array([140, 50, 40])
        self.pink_upper = np.array([179, 255, 255])

        # HSV range for blue clothing
        self.blue_lower = np.array([90, 50, 40])
        self.blue_upper = np.array([135, 255, 255])

        # Minimum proportion of colored pixels
        self.minimum_color_ratio = 0.025

        # Minimum difference between pink and blue ratios
        self.minimum_color_difference = 0.015

    # --------------------------------------------------
    # Extract torso region
    # --------------------------------------------------

    def get_torso_region(self, frame, detection):

        image_height, image_width = frame.shape[:2]

        bbox = detection.get("bbox")
        keypoints = detection.get("keypoints")

        # Read bounding box
        if bbox is not None:
            x, y, width, height = map(float, bbox)
        else:
            x, y, width, height = 0, 0, image_width, image_height

        # Read YOLO Pose keypoints
        if keypoints is not None:
            keypoints = np.asarray(keypoints)
        else:
            keypoints = np.empty((0, 3))

        valid_pose = (
            keypoints.ndim == 2
            and keypoints.shape[0] >= 13
            and keypoints.shape[1] >= 3
        )

        if valid_pose:

            # COCO indices:
            # 5, 6: shoulders
            # 11, 12: hips

            shoulders = keypoints[[5, 6]]
            hips = keypoints[[11, 12]]

            valid_shoulders = shoulders[
                shoulders[:, 2] >= 0.25
            ]

            valid_hips = hips[
                hips[:, 2] >= 0.25
            ]

        else:
            valid_shoulders = np.empty((0, 3))
            valid_hips = np.empty((0, 3))

        # Estimate torso using keypoints
        if (
            len(valid_shoulders) > 0
            and len(valid_hips) > 0
        ):

            top_y = np.mean(valid_shoulders[:, 1])
            bottom_y = np.mean(valid_hips[:, 1])

            center_x = np.mean(
                np.concatenate(
                    [valid_shoulders[:, 0], valid_hips[:, 0]]
                )
            )

            if bottom_y > top_y:

                torso_width = max(
                    width * 0.45,
                    24
                )

                x1 = int(center_x - torso_width / 2)
                x2 = int(center_x + torso_width / 2)

                y1 = int(
                    top_y + (bottom_y - top_y) * 0.05
                )

                y2 = int(
                    bottom_y - (bottom_y - top_y) * 0.05
                )

            else:
                x1 = x2 = y1 = y2 = 0

        else:
            x1 = x2 = y1 = y2 = 0

        # Fallback: use bounding box
        if x2 <= x1 or y2 <= y1:

            x1 = int(x + width * 0.20)
            x2 = int(x + width * 0.80)

            y1 = int(y + height * 0.22)
            y2 = int(y + height * 0.65)

        # Keep coordinates inside the image
        x1 = max(0, min(x1, image_width))
        x2 = max(0, min(x2, image_width))

        y1 = max(0, min(y1, image_height))
        y2 = max(0, min(y2, image_height))

        if x2 <= x1 or y2 <= y1:
            return None

        # Return cropped torso region
        return frame[y1:y2, x1:x2]

    # --------------------------------------------------
    # Identify runner using clothing color
    # --------------------------------------------------

    def identify(self, frame, detection):

        torso = self.get_torso_region(
            frame,
            detection
        )

        if torso is None or torso.size == 0:
            return None, 0.0

        hsv = cv2.cvtColor(
            torso,
            cv2.COLOR_BGR2HSV
        )

        # Detect pink pixels
        pink_mask = cv2.inRange(
            hsv,
            self.pink_lower,
            self.pink_upper
        )

        # Detect blue pixels
        blue_mask = cv2.inRange(
            hsv,
            self.blue_lower,
            self.blue_upper
        )

        total_pixels = torso.shape[0] * torso.shape[1]

        if total_pixels == 0:
            return None, 0.0

        pink_ratio = (
            np.count_nonzero(pink_mask) / total_pixels
        )

        blue_ratio = (
            np.count_nonzero(blue_mask) / total_pixels
        )

        identity = None
        score = 0.0

        # Identify YOU
        if (
            pink_ratio >= self.minimum_color_ratio
            and pink_ratio - blue_ratio
            >= self.minimum_color_difference
        ):

            identity = "Cecilia"
            score = pink_ratio - blue_ratio

        # Identify FATHER
        elif (
            blue_ratio >= self.minimum_color_ratio
            and blue_ratio - pink_ratio
            >= self.minimum_color_difference
        ):

            identity = "Fer"
            score = blue_ratio - pink_ratio

        return identity, score
