
import cv2
import numpy as np
from collections import deque, Counter


# ==================================================
# 1. SHAPE CLASSIFICATION
# ==================================================

def classify_shape(contour, min_area=250):
    """
    Classify a contour as triangle, circle, cross or unknown.
    """

    area = cv2.contourArea(contour)

    if area < min_area:
        return "unknown"

    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return "unknown"

    # Polygon approximation
    epsilon = 0.018 * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)

    vertices = len(approx)

    # Circularity
    circularity = (4 * np.pi * area) / (perimeter ** 2)

    # Solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    if hull_area == 0:
        return "unknown"

    solidity = area / hull_area

    # Bounding box
    x, y, w, h = cv2.boundingRect(contour)

    aspect_ratio = w / float(h)
    extent = area / float(w * h)

    # Triangle
    if vertices == 3 and cv2.isContourConvex(approx):
        return "triangle"

    # Circle
    if (
        circularity > 0.78
        and 0.75 < aspect_ratio < 1.33
    ):
        return "circle"

    # Cross
    if (
        8 <= vertices <= 16
        and solidity < 0.88
        and 0.65 < aspect_ratio < 1.55
        and 0.25 < extent < 0.75
    ):
        return "cross"

    return "unknown"


# ==================================================
# 2. SECURITY SYSTEM
# ==================================================

class SecuritySystem:

    def __init__(
        self,
        roi=(440, 160, 840, 560),
        absence_threshold=15
    ):

        # Region of interest
        self.roi_x1, self.roi_y1, self.roi_x2, self.roi_y2 = roi

        # Minimum contour area
        self.min_area = 250

        # Color ranges in HSV
        self.color_ranges = {

            "red": [
                (np.array([0, 100, 80]), np.array([10, 255, 255])),
                (np.array([170, 100, 80]), np.array([179, 255, 255]))
            ],

            "yellow": [
                (np.array([20, 100, 100]), np.array([35, 255, 255]))
            ],

            "green": [
                (np.array([36, 70, 50]), np.array([85, 255, 255]))
            ],

            "blue": [
                (np.array([90, 80, 50]), np.array([130, 255, 255]))
            ]
        }

        # Expected color-shape sequence
        self.expected_sequence = [
            ("red", "cross"),
            ("yellow", "circle"),
            ("green", "triangle"),
            ("blue", "cross")
        ]

        # Access state
        self.access_granted = False
        self.unlocked = False

        # Registered sequence
        self.detected_sequence = []

        # Card registration
        self.card_registered = False
        self.absence_frames = 0
        self.absence_threshold = absence_threshold

        # Temporal validation
        self.detection_history = deque(maxlen=9)
        self.required_votes = 6

        # Error display
        self.error_frames = 0

        # Last detection
        self.last_detection = None

    # --------------------------------------------------
    # Detect the best colored shape
    # --------------------------------------------------

    def detect_shape(self, roi):

        # Smooth image to reduce noise
        blurred = cv2.GaussianBlur(
            roi,
            (5, 5),
            0
        )

        hsv = cv2.cvtColor(
            blurred,
            cv2.COLOR_BGR2HSV
        )

        best_detection = None
        best_contour = None
        best_area = self.min_area

        # Morphological kernels
        kernel_open = np.ones((3, 3), np.uint8)
        kernel_close = np.ones((5, 5), np.uint8)

        for color, ranges in self.color_ranges.items():

            mask = np.zeros(
                hsv.shape[:2],
                dtype=np.uint8
            )

            # Combine HSV ranges
            for lower, upper in ranges:

                current_mask = cv2.inRange(
                    hsv,
                    lower,
                    upper
                )

                mask = cv2.bitwise_or(
                    mask,
                    current_mask
                )

            # Remove small noise
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel_open
            )

            # Connect small gaps
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel_close
            )

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:

                area = cv2.contourArea(contour)

                if area <= best_area:
                    continue

                shape = classify_shape(
                    contour,
                    self.min_area
                )

                if shape == "unknown":
                    continue

                best_area = area
                best_detection = (color, shape)
                best_contour = contour

        return best_detection, best_contour

    # --------------------------------------------------
    # Process one frame
    # --------------------------------------------------

    def update(self, frame):

        output = frame.copy()

        # Extract ROI
        roi = frame[
            self.roi_y1:self.roi_y2,
            self.roi_x1:self.roi_x2
        ]

        if roi.size == 0:
            raise ValueError(
                "The security ROI is outside the frame boundaries."
            )

        # Detect color and shape
        detection, contour = self.detect_shape(roi)

        self.last_detection = detection

        # Draw detected contour
        if contour is not None:

            contour_global = contour.copy()

            contour_global[:, 0, 0] += self.roi_x1
            contour_global[:, 0, 1] += self.roi_y1

            cv2.drawContours(
                output,
                [contour_global],
                -1,
                (0, 255, 0),
                2
            )

        # --------------------------------------------------
        # Temporal validation and card registration
        # --------------------------------------------------

        if detection is not None:

            self.absence_frames = 0

            if not self.card_registered and not self.unlocked:

                self.detection_history.append(detection)

        else:

            self.absence_frames += 1

            self.detection_history.append(None)

            # Allow a new card after the previous one is removed
            if self.absence_frames >= self.absence_threshold:

                self.card_registered = False
                self.detection_history.clear()

        # --------------------------------------------------
        # Check temporal consensus
        # --------------------------------------------------

        vote_counts = Counter(
            item
            for item in self.detection_history
            if item is not None
        )

        stable_detection = None
        stable_votes = 0

        if vote_counts:

            stable_detection, stable_votes = vote_counts.most_common(1)[0]

        # Register only after sufficient agreement
        if (
            not self.card_registered
            and not self.unlocked
            and detection is not None
            and detection == stable_detection
            and stable_votes >= self.required_votes
        ):

            self.card_registered = True

            detected_item = stable_detection

            print("Detected:", detected_item)

            position = len(self.detected_sequence)

            # Check expected sequence
            if detected_item != self.expected_sequence[position]:

                print("Incorrect card.")

                self.detected_sequence = []
                self.error_frames = 45

            else:

                self.detected_sequence.append(detected_item)

                print(
                    "Correct card:",
                    len(self.detected_sequence),
                    "/",
                    len(self.expected_sequence)
                )

                # Check if the sequence is complete
                if self.detected_sequence == self.expected_sequence:

                    self.unlocked = True
                    self.access_granted = True

                    print("ACCESS GRANTED")

        # --------------------------------------------------
        # Display detection information
        # --------------------------------------------------

        if detection is not None:

            color, shape = detection

            detection_text = (
                f"Detected: {color.upper()} - {shape.upper()}"
            )

        else:

            detection_text = "Detected: NONE"

        cv2.putText(
            output,
            detection_text,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Display temporal validation
        cv2.putText(
            output,
            f"Stable votes: {stable_votes}/{self.required_votes}",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # Display sequence
        sequence_text = " -> ".join(
            f"{color.upper()} {shape.upper()}"
            for color, shape in self.detected_sequence
        )

        if not sequence_text:
            sequence_text = "Empty"

        cv2.putText(
            output,
            f"Sequence: {sequence_text}",
            (30, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # --------------------------------------------------
        # Access status
        # --------------------------------------------------

        if self.unlocked:

            status_text = "ACCESS GRANTED"
            status_color = (0, 255, 0)

        elif self.error_frames > 0:

            status_text = "INCORRECT SEQUENCE"
            status_color = (0, 0, 255)

            self.error_frames -= 1

        else:

            status_text = "ACCESS LOCKED"
            status_color = (0, 165, 255)

        cv2.putText(
            output,
            status_text,
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2
        )

        # --------------------------------------------------
        # Draw ROI
        # --------------------------------------------------

        cv2.rectangle(
            output,
            (self.roi_x1, self.roi_y1),
            (self.roi_x2, self.roi_y2),
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            "Place the card here",
            (self.roi_x1, self.roi_y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        return output

    # --------------------------------------------------
    # Reset security system
    # --------------------------------------------------

    def reset(self):

        self.detected_sequence = []

        self.unlocked = False
        self.access_granted = False

        self.card_registered = False
        self.absence_frames = 0

        self.detection_history.clear()

        self.error_frames = 0

        self.last_detection = None

        print("Security system reset.")
