
import cv2
import numpy as np
import os

from modulos.procesamiento_video import VideoProcessor
from modulos.deteccion_estimacion import PoseEstimator
from modulos.tracking_multiobjeto import MultiObjectTracker
from modulos.deteccion_llegada import FinishLineDetector


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

VIDEO_PATH = "data/videos/prueba.mp4"
MODEL_PATH = "yolo26n-pose.pt"

FINISH_X_RATIO = 0.1

WINDOW_NAME = "Finish Line Test"

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

SNAPSHOT_TIME = 2.7

SELECTED_IDS = {3, 5, 2}


# --------------------------------------------------
# 2. Initialize modules
# --------------------------------------------------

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

finish_detector = FinishLineDetector()


# --------------------------------------------------
# 3. Video information
# --------------------------------------------------

fps = processor.fps
width = processor.width
height = processor.height

finish_x = int(width * FINISH_X_RATIO)

frame_number = 0

snapshot_frame_number = int(
    np.floor(SNAPSHOT_TIME * fps)
) + 1

snapshot_frame = None
snapshot_tracks = []

print("\nVIDEO INFORMATION")
print("-------------------------")
print(f"Resolution: {width} x {height}")
print(f"FPS: {fps}")
print(f"Finish line X: {finish_x}")
print(f"Snapshot time: {SNAPSHOT_TIME} s")
print(f"Snapshot frame: {snapshot_frame_number}")


# --------------------------------------------------
# 4. Create display window
# --------------------------------------------------

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT
)


# --------------------------------------------------
# 5. Main processing loop
# --------------------------------------------------

try:

    while True:

        frame = processor.read_frame()

        if frame is None:
            break

        frame_number += 1

        # ------------------------------------------
        # Pose detection
        # ------------------------------------------

        detections = pose_estimator.detect(frame)

        # Estimate torso position for each detection
        for detection in detections:

            detection["torso_position"] = (
                pose_estimator.get_torso_position(detection)
            )

        # ------------------------------------------
        # Multi-object tracking
        # ------------------------------------------

        tracks = tracker.update(detections)

        # ------------------------------------------
        # Capture full scene at selected time
        # ------------------------------------------

        if frame_number == snapshot_frame_number:

            snapshot_frame = frame.copy()

            snapshot_tracks = [
                {
                    "id": track["id"],
                    "bbox": track["bbox"],
                    "torso_position": track["torso_position"],
                    "detected": track["detected"]
                }
                for track in tracks
                if track["id"] in SELECTED_IDS
                and track["detected"]
            ]

        # ------------------------------------------
        # Finish line detection
        # ------------------------------------------

        new_finishers = finish_detector.update(
            tracks=tracks,
            finish_x=finish_x,
            frame_number=frame_number,
            fps=fps
        )

        # ------------------------------------------
        # Draw tracked runners
        # ------------------------------------------

        for track in tracks:

            track_id = track["id"]
            detected = track["detected"]

            x, y, w, h = track["bbox"]

            # Green: actual detection
            # Orange: Kalman prediction
            if detected:
                color = (0, 255, 0)
            else:
                color = (0, 165, 255)

            cv2.rectangle(
                frame,
                (int(x), int(y)),
                (int(x + w), int(y + h)),
                color,
                2
            )

            cv2.putText(
                frame,
                f"ID: {track_id}",
                (int(x), int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            # Draw torso only when detected
            torso_position = track["torso_position"]

            if detected and torso_position is not None:

                torso_x, torso_y = torso_position

                cv2.circle(
                    frame,
                    (int(torso_x), int(torso_y)),
                    7,
                    (255, 0, 0),
                    -1
                )

        # ------------------------------------------
        # Print new finishers
        # ------------------------------------------

        for runner in new_finishers:

            print("\nRUNNER FINISHED")
            print("-------------------------")
            print(f"ID: {runner['id']}")
            print(f"Crossing frame: {runner['frame']:.3f}")
            print(f"Finish time: {runner['time']:.4f} s")

        # ------------------------------------------
        # Show frame
        # ------------------------------------------

        display_frame = cv2.resize(
            frame,
            (DISPLAY_WIDTH, DISPLAY_HEIGHT)
        )

        display_finish_x = int(
            finish_x * DISPLAY_WIDTH / width
        )

        cv2.line(
            display_frame,
            (display_finish_x, 0),
            (display_finish_x, DISPLAY_HEIGHT),
            (0, 0, 255),
            2
        )

        cv2.imshow(
            WINDOW_NAME,
            display_frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break


finally:

    processor.release()


# --------------------------------------------------
# 6. Generate simultaneous finish snapshot
# --------------------------------------------------

if snapshot_frame is not None:

    # Draw finish line
    cv2.line(
        snapshot_frame,
        (finish_x, 0),
        (finish_x, height),
        (0, 0, 255),
        4
    )

    # Draw selected runners
    for track in snapshot_tracks:

        track_id = track["id"]
        x, y, w, h = track["bbox"]

        cv2.rectangle(
            snapshot_frame,
            (int(x), int(y)),
            (int(x + w), int(y + h)),
            (0, 255, 0),
            4
        )

        cv2.putText(
            snapshot_frame,
            f"Runner {track_id}",
            (int(x), max(40, int(y) - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

    # Create output directory
    os.makedirs("data/results", exist_ok=True)

    # Save full-resolution image
    output_path = "data/results/simultaneous_finish.png"

    cv2.imwrite(
        output_path,
        snapshot_frame
    )

    print("\nSimultaneous snapshot generated.")
    print(f"Snapshot time: approximately {SNAPSHOT_TIME} s")
    print(f"Detected selected runners: {len(snapshot_tracks)}")
    print(f"Saved to: {output_path}")

    if len(snapshot_tracks) < 3:
        print(
            "WARNING: Not all three selected runners "
            "were visible or detected."
        )

else:

    print("\nCould not capture the selected frame.")
    print("Check that the video was processed until 2.7 seconds.")


# --------------------------------------------------
# 7. Display final finish order
# --------------------------------------------------

print("\nFINAL FINISH ORDER")
print("-------------------------")

# Create black screen
result_screen = np.zeros(
    (DISPLAY_HEIGHT, DISPLAY_WIDTH, 3),
    dtype=np.uint8
)

# Display title
cv2.putText(
    result_screen,
    "FINISH ORDER",
    (60, 100),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.5,
    (255, 255, 255),
    3,
    cv2.LINE_AA
)

# Display runners
for index, runner in enumerate(
    finish_detector.finish_order
):

    text = (
        f"{index + 1}. Runner {runner['id']} "
        f"- {runner['time']:.3f} s"
    )

    cv2.putText(
        result_screen,
        text,
        (60, 180 + index * 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3,
        cv2.LINE_AA
    )

    print(
        f"{index + 1}. Runner {runner['id']} "
        f"- {runner['time']:.4f} s"
    )

# Show final results
cv2.imshow(
    WINDOW_NAME,
    result_screen
)

print("\nPress any key to close.")

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nTest finished.")
