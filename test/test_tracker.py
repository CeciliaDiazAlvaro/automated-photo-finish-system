
import os
import cv2

from modulos.procesamiento_video import VideoProcessor
from modulos.deteccion_estimacion import PoseEstimator
from modulos.tracking_multiobjeto import MultiObjectTracker


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    PROJECT_DIR, "data", "videos", "prueba.mp4"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "yolo26n-pose.pt"
)


# Initialize modules
processor = VideoProcessor(VIDEO_PATH)

pose_estimator = PoseEstimator(
    model_path=MODEL_PATH
)

tracker = MultiObjectTracker(
    max_distance=80,
    max_missed=10,
    distance_weight=0.7,
    iou_weight=0.3
)


print("Starting multi-object tracking test...")
print("Press 'q' to exit.")


try:

    while True:

        frame = processor.read_frame()

        if frame is None:
            print("End of video.")
            break

        # Detect people and estimate their poses
        detections = pose_estimator.detect(frame)

        # Add torso position to every detection
        for detection in detections:

            detection["torso_position"] = (
                pose_estimator.get_torso_position(detection)
            )

        # Update the tracker
        tracks = tracker.update(detections)

        output = frame.copy()

        # Draw active tracks
        for track in tracks:

            x, y, width, height = track["bbox"]

            track_id = track["id"]
            detected = track["detected"]
            missed_frames = track["missed_frames"]

            # Green: real detection
            # Orange: Kalman prediction
            if detected:
                color = (0, 200, 0)
                status = "DETECTED"
            else:
                color = (0, 140, 255)
                status = "PREDICTED"

            cv2.rectangle(
                output,
                (int(x), int(y)),
                (int(x + width), int(y + height)),
                color,
                2
            )

            label = f"ID {track_id} - {status}"

            if not detected:
                label += f" ({missed_frames})"

            cv2.putText(
                output,
                label,
                (int(x), max(25, int(y) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            # Draw torso position only when currently detected
            torso = track["torso_position"]

            if detected and torso is not None:

                torso_x, torso_y = torso

                cv2.circle(
                    output,
                    (int(torso_x), int(torso_y)),
                    5,
                    (0, 0, 255),
                    -1
                )

        # Display tracking information
        cv2.putText(
            output,
            f"Active tracks: {len(tracks)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        cv2.namedWindow(
            "Multi-Object Tracking Validation",
            cv2.WINDOW_NORMAL
        )
        cv2.resizeWindow(
            "Multi-Object Tracking Validation",
            1280,
            720
        )

        cv2.imshow(
            "Multi-Object Tracking Validation",
            output
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    processor.release()

    print("Tracking test finished.")
