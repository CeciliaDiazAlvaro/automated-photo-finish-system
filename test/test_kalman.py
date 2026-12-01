
import os
import cv2
import numpy as np

from modulos.procesamiento_video import VideoProcessor
from modulos.deteccion_estimacion import PoseEstimator
from modulos.kalman_tracker import KalmanTracker


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    PROJECT_DIR, "data", "videos", "videoplayback.mp4"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "yolo26n-pose.pt"
)


# Initialize modules
processor = VideoProcessor(VIDEO_PATH)

pose_estimator = PoseEstimator(
    model_path=MODEL_PATH
)

# Independent Kalman filters for each detected person
kalman_filters = {}

# Store previous detections to initialize velocity
previous_positions = {}

# Configure display
WINDOW_NAME = "Kalman Filter Validation"

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
#cv2.resizeWindow(WINDOW_NAME, 1280, 720)

print("Starting Kalman validation...")
print("Press 'q' to exit.")


try:

    while True:

        frame = processor.read_frame()

        if frame is None:
            break

        detections = pose_estimator.detect(frame)

        output = frame.copy()

        for index, detection in enumerate(detections):

            cx, cy = detection["centroid"]
            measured_x = float(cx)
            measured_y = float(cy)

            # Create a filter the first time a person is detected
            if index not in kalman_filters:

                kalman_filters[index] = KalmanTracker(
                    measured_x,
                    measured_y
                )

                previous_positions[index] = (
                    measured_x,
                    measured_y
                )

                # No previous prediction is available yet
                continue

            kalman = kalman_filters[index]

            # Predict position before using the new measurement
            predicted_x, predicted_y = kalman.predict()

            # Correct prediction using YOLO detection
            corrected_x, corrected_y = kalman.correct(
                measured_x,
                measured_y
            )

            # Draw YOLO measurement (blue)
            cv2.circle(
                output,
                (int(measured_x), int(measured_y)),
                5,
                (255, 0, 0),
                -1
            )

            # Draw Kalman prediction (orange)
            cv2.circle(
                output,
                (int(predicted_x), int(predicted_y)),
                9,
                (0, 165, 255),
                2
            )

            # Draw corrected position (green)
            cv2.circle(
                output,
                (int(corrected_x), int(corrected_y)),
                5,
                (0, 255, 0),
                -1
            )

            # Draw prediction error
            prediction_error = np.sqrt(
                (predicted_x - measured_x) ** 2
                + (predicted_y - measured_y) ** 2
            )

            cv2.putText(
                output,
                f"Prediction error: {prediction_error:.2f} px",
                (int(measured_x) + 10, int(measured_y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            previous_positions[index] = (
                measured_x,
                measured_y
            )

        # Legend
        legend = [
            ("Orange: Kalman prediction", (0, 165, 255)),
            ("Blue: YOLO detection", (255, 0, 0)),
            ("Green: Kalman correction", (0, 255, 0))
        ]

        for i, (label, color) in enumerate(legend):

            cv2.putText(
                output,
                label,
                (20, 35 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        cv2.imshow(WINDOW_NAME, output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    processor.release()
    cv2.destroyAllWindows()

    print("Kalman validation finished.")
