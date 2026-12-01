
import os
import cv2
import numpy as np

from modulos.procesamiento_video import VideoProcessor
from modulos.deteccion_estimacion import PoseEstimator
from modulos.tracking_multiobjeto import MultiObjectTracker
from modulos.deteccion_llegada import FinishLineDetector
from modulos.identificacion_corredores import RunnerIdentifier
from modulos.seguridad import SecuritySystem


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    PROJECT_DIR, "data", "videos", "demo.mp4"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "yolo26n-pose.pt"
)

CALIBRATION_PATH = os.path.join(
    PROJECT_DIR, "data", "calibration_parameters.npz"
)

# Camera calibration
USE_CALIBRATION = False

# Security configuration
SECURITY_MODE = "camera"  # "camera" or "video"
SECURITY_CAMERA_INDEX = 0
SECURITY_WINDOW_NAME = "Security Camera"

# Finish line position
FINISH_X_RATIO = 0.77

# Photo-finish configuration
STRIP_WIDTH = 4

PHOTO_FINISH_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "results",
    "photo_finish.png"
)

# Tracking parameters
MAX_DISTANCE = 150
MAX_MISSED = 10
DISTANCE_WEIGHT = 0.7
IOU_WEIGHT = 0.3

# Display
WINDOW_NAME = "Automated Photo-Finish System"
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720


# ==================================================
# 2. CAMERA CALIBRATION
# ==================================================

def load_calibration():

    if not os.path.exists(CALIBRATION_PATH):
        raise FileNotFoundError(
            f"Calibration file not found: {CALIBRATION_PATH}"
        )

    data = np.load(CALIBRATION_PATH)

    intrinsics = data["intrinsics"]
    dist_coeffs = data["dist_coeffs"]

    data.close()

    return intrinsics, dist_coeffs


# ==================================================
# 3. PHOTO-FINISH GENERATION
# ==================================================

def generate_photo_finish(strips, finish_order):

    if len(strips) == 0:
        print("No image strips available.")
        return

    # Build temporal image
    photo_finish = np.concatenate(
        strips,
        axis=1
    )

    image_height, image_width = photo_finish.shape[:2]

    print("\nGenerating photo-finish...")
    print(f"Image dimensions: {image_width} x {image_height}")

    # Marker colors (BGR)
    marker_colors = [
        (200, 120, 50),
        (80, 180, 80),
        (0, 140, 255),
        (180, 80, 180),
        (50, 200, 220)
    ]

    # Draw finish markers
    for index, runner in enumerate(finish_order):

        marker_x = int(round(
            (runner["frame"] - 1) * STRIP_WIDTH
            + STRIP_WIDTH // 2
        ))

        marker_x = max(
            0,
            min(marker_x, image_width - 1)
        )

        color = marker_colors[index % len(marker_colors)]

        # Draw vertical finish marker
        cv2.line(
            photo_finish,
            (marker_x, 0),
            (marker_x, image_height - 1),
            color,
            2
        )

        # Runner label
        identity = runner.get("identity")

        if identity is not None:
            runner_name = identity
        else:
            runner_name = f"RUNNER {runner['id']}"

        label = (
            f"{runner_name} "
            f"- {runner['time']:.3f}s"
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        (text_width, text_height), _ = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        # Center label around its finish marker
        text_x = marker_x - text_width // 2

        # Keep label inside image boundaries
        text_x = max(
            5,
            min(text_x, image_width - text_width - 5)
        )

        # Distribute labels across different heights
        text_y = 30 + index * 40

        # Black background
        cv2.rectangle(
            photo_finish,
            (text_x - 5, text_y - text_height - 7),
            (text_x + text_width + 5, text_y + 7),
            (0, 0, 0),
            -1
        )

        # White text
        cv2.putText(
            photo_finish,
            label,
            (text_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    # Save photo-finish
    os.makedirs(
        os.path.dirname(PHOTO_FINISH_PATH),
        exist_ok=True
    )

    success = cv2.imwrite(
        PHOTO_FINISH_PATH,
        photo_finish
    )

    if not success:
        raise IOError("Could not save photo-finish image.")

    print(f"Photo-finish saved at: {PHOTO_FINISH_PATH}")
    print("\nPhoto-finish generated and saved.")


# ==================================================
# 4. MAIN FUNCTION
# ==================================================

def main():

    processor = None
    security_camera = None

    finish_detector = FinishLineDetector()

    # Store image strips for photo-finish
    strips = []

    try:

        # ==================================================
        # 4.0 SECURITY AUTHORIZATION
        # ==================================================

        security = SecuritySystem()

        if SECURITY_MODE == "camera":

            security_camera = cv2.VideoCapture(
                SECURITY_CAMERA_INDEX,
                cv2.CAP_DSHOW
            )

            if not security_camera.isOpened():
                raise ValueError(
                    "Could not open security camera."
                )

            cv2.namedWindow(
                SECURITY_WINDOW_NAME,
                cv2.WINDOW_NORMAL
            )

            print("Security system using independent camera.")

        elif SECURITY_MODE == "video":

            print("Security system using main video.")

            processor = VideoProcessor(VIDEO_PATH)

            print("\nVideo information:")
            print(processor.get_video_info())

        else:

            raise ValueError(
                "Invalid SECURITY_MODE. Use 'camera' or 'video'."
            )

        print("\nWaiting for security authorization...")
        print("Press 'q' or ESC to exit.")

        while not security.access_granted:

            if SECURITY_MODE == "camera":

                # Read only from security camera
                ret, security_frame = security_camera.read()

                if not ret:
                    raise ValueError(
                        "Could not read from security camera."
                    )

                security_output = security.update(
                    security_frame
                )

                cv2.imshow(
                    SECURITY_WINDOW_NAME,
                    security_output
                )

            else:

                # Read main video for security
                frame = processor.read_frame()

                if frame is None:
                    print("End of video during security check.")
                    break

                security_output = security.update(frame)

                cv2.imshow(
                    WINDOW_NAME,
                    security_output
                )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                print("Program interrupted by user.")
                return

        if not security.access_granted:

            print("Security authorization not granted.")
            return

        print("\nACCESS GRANTED.")
        print("Starting main video processing...")

        # Release security camera after authorization
        if security_camera is not None:

            security_camera.release()
            security_camera = None

            cv2.destroyWindow(
                SECURITY_WINDOW_NAME
            )

        # ==================================================
        # 4.1 INITIALIZE MAIN VIDEO
        # ==================================================

        if processor is None:

            processor = VideoProcessor(VIDEO_PATH)

            print("\nVideo information:")
            print(processor.get_video_info())

        if processor.fps <= 0:
            raise ValueError("Invalid video FPS.")

        # Define finish line position
        finish_x = int(
            processor.width * FINISH_X_RATIO
        )

        print(f"\nFinish line position: {finish_x}")

        # ==================================================
        # 4.2 LOAD CAMERA CALIBRATION
        # ==================================================

        intrinsics = None
        dist_coeffs = None

        if USE_CALIBRATION:

            intrinsics, dist_coeffs = load_calibration()

            print("Camera calibration loaded.")

        else:

            print("Camera calibration disabled.")

        # ==================================================
        # 4.3 INITIALIZE YOLO POSE ESTIMATOR
        # ==================================================

        pose_estimator = PoseEstimator(
            model_path=MODEL_PATH
        )

        # ==================================================
        # 4.4 INITIALIZE RUNNER IDENTIFIER
        # ==================================================

        runner_identifier = RunnerIdentifier()

        print("Runner identification initialized.")

        # ==================================================
        # 4.5 INITIALIZE MULTI-OBJECT TRACKER
        # ==================================================

        tracker = MultiObjectTracker(
            max_distance=MAX_DISTANCE,
            max_missed=MAX_MISSED,
            distance_weight=DISTANCE_WEIGHT,
            iou_weight=IOU_WEIGHT
        )

        # ==================================================
        # 4.6 INITIALIZE DISPLAY WINDOW
        # ==================================================

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            DISPLAY_WIDTH,
            DISPLAY_HEIGHT
        )

        print("\nStarting tracking...")
        print("Press 'q' or ESC to exit.")

        # ==================================================
        # 5. MAIN VIDEO LOOP
        # ==================================================

        while True:

            # ----------------------------------------------
            # Read next frame
            # ----------------------------------------------

            frame = processor.read_frame()

            if frame is None:

                print("End of video.")
                break

            # ----------------------------------------------
            # Apply camera calibration
            # ----------------------------------------------

            if USE_CALIBRATION:

                frame = cv2.undistort(
                    frame,
                    intrinsics,
                    dist_coeffs
                )

            # ----------------------------------------------
            # Extract finish line strip
            # ----------------------------------------------

            strip_x1 = finish_x - STRIP_WIDTH // 2
            strip_x2 = strip_x1 + STRIP_WIDTH

            strip = frame[
                :,
                strip_x1:strip_x2
            ].copy()

            strips.append(strip)

            # ==================================================
            # 6. YOLO POSE ESTIMATION
            # ==================================================

            detections = pose_estimator.detect(frame)

            # ==================================================
            # 7. RUNNER IDENTIFICATION
            # ==================================================

            for detection in detections:

                identity, identity_score = (
                    runner_identifier.identify(
                        frame,
                        detection
                    )
                )

                detection["identity"] = identity
                detection["identity_score"] = identity_score

            # ==================================================
            # 8. MULTI-OBJECT TRACKING
            # ==================================================

            tracks = tracker.update(detections)

            # ==================================================
            # 9. FINISH LINE DETECTION
            # ==================================================

            new_finishers = finish_detector.update(
                tracks,
                finish_x,
                processor.frame_number,
                processor.fps
            )

            for runner in new_finishers:

                identity = runner.get("identity")

                if identity is not None:
                    runner_name = identity
                else:
                    runner_name = f"Runner {runner['id']}"

                print(
                    f"{runner_name} finished "
                    f"at {runner['time']:.3f} seconds."
                )

            # ==================================================
            # 10. DRAW TRACKING RESULTS
            # ==================================================

            output = frame.copy()

            for track in tracks:

                x, y, width, height = track["bbox"]

                track_id = track["id"]
                detected = track["detected"]
                missed_frames = track["missed_frames"]

                identity = track.get("identity")

                if detected:

                    color = (80, 180, 80)

                else:

                    color = (0, 140, 255)

                # Draw bounding box
                cv2.rectangle(
                    output,
                    (int(x), int(y)),
                    (int(x + width), int(y + height)),
                    color,
                    2
                )

                # Draw runner identity
                if identity is not None:
                    label = identity
                else:
                    label = f"RUNNER {track_id}"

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

                # Draw torso position
                torso = track["torso_position"]

                if detected and torso is not None:

                    torso_x, torso_y = torso

                    cv2.circle(
                        output,
                        (int(torso_x), int(torso_y)),
                        15,
                        (0, 0, 255),
                        -1
                    )

            # ==================================================
            # 11. DISPLAY STATISTICS
            # ==================================================

            # Active tracks
            cv2.rectangle(
                output,
                (10, 38),
                (340, 88),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                output,
                f"Active tracks: {len(tracks)}",
                (22, 73),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (255, 255, 255),
                3
            )

            # Finished runners
            cv2.rectangle(
                output,
                (10, 98),
                (370, 148),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                output,
                f"Finished runners: {len(finish_detector.finish_order)}",
                (22, 133),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (255, 255, 255),
                3
            )

            # ==================================================
            # 12. RESIZE FRAME AND DRAW FINISH LINE
            # ==================================================

            display_frame = cv2.resize(
                output,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

            display_finish_x = int(
                finish_x * DISPLAY_WIDTH / processor.width
            )

            cv2.line(
                display_frame,
                (display_finish_x, 0),
                (display_finish_x, DISPLAY_HEIGHT),
                (0, 0, 255),
                2
            )

            # Show final output
            cv2.imshow(
                WINDOW_NAME,
                display_frame
            )

            # ==================================================
            # 13. KEYBOARD CONTROL
            # ==================================================

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:

        # ==================================================
        # 14. RELEASE VIDEO RESOURCES
        # ==================================================

        if processor is not None:
            processor.release()

        if security_camera is not None:
            security_camera.release()

        cv2.destroyAllWindows()

    # ==================================================
    # 15. GENERATE PHOTO-FINISH
    # ==================================================

    generate_photo_finish(
        strips,
        finish_detector.finish_order
    )

    # ==================================================
    # 16. DISPLAY FINAL FINISH ORDER
    # ==================================================

    print("\nProcessing finished.")
    print("\nFINAL FINISH ORDER")
    print("-------------------------")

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
        3
    )

    # Display runners
    for index, runner in enumerate(
        finish_detector.finish_order
    ):

        identity = runner.get("identity")

        if identity is not None:
            runner_name = identity
        else:
            runner_name = f"Runner {runner['id']}"

        text = (
            f"{index + 1}. {runner_name} "
            f"- {runner['time']:.3f} s"
        )

        cv2.putText(
            result_screen,
            text,
            (60, 180 + index * 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (200, 120, 50),
            3,
            cv2.LINE_AA
        )

        print(
            f"{index + 1}. {runner_name} "
            f": {runner['time']:.4f} s"
        )

    # Show final results
    cv2.imshow(
        WINDOW_NAME,
        result_screen
    )

    print("\nPress any key to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ==================================================
# 17. PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
