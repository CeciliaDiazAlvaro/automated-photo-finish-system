
import os
import cv2

from modulos.procesamiento_video import VideoProcessor
from modulos.deteccion_estimacion import PoseEstimator


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "videos",
    "videoplayback.mp4"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "yolo26n-pose.pt"
)


# --------------------------------------------------
# 2. Initialize video and pose estimator
# --------------------------------------------------

processor = VideoProcessor(VIDEO_PATH)

pose_estimator = PoseEstimator(
    model_path=MODEL_PATH
)

print("Video information:")
print(processor.get_video_info())

print("\nStarting pose estimation...")


# --------------------------------------------------
# 3. Process video frame by frame
# --------------------------------------------------

try:

    while True:

        # Read the next frame
        frame = processor.read_frame()

        if frame is None:
            print("End of video.")
            break

        # Detect people and estimate their poses
        detections = pose_estimator.detect(frame)

        # Draw bounding boxes, skeletons and torso positions
        output = pose_estimator.draw_detections(
            frame,
            detections
        )

        # Display number of detected people
        cv2.putText(
            output,
            f"People Detected: {len(detections)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 180, 0),
            2
        )

        # Show processed frame
        cv2.imshow("YOLO Pose Estimation", output)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    # Release resources
    processor.release()

    print("Pose estimation test finished.")
