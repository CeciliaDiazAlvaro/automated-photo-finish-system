
import os
import time
import cv2
import torch
import numpy as np

from modulos.procesamiento_video import VideoProcessor
from modulos.deteccion_estimacion import PoseEstimator
from modulos.tracking_multiobjeto import MultiObjectTracker


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    PROJECT_DIR, "data", "videos", "demo.mp4"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "yolo26n-pose.pt"
)

MAX_DISTANCE = 80
MAX_MISSED = 10

CONFIDENCE_THRESHOLD = 0.35
KEYPOINT_THRESHOLD = 0.30
IMAGE_SIZE = 480

WINDOW_NAME = "Performance Test"
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

SHOW_VIDEO = False


# --------------------------------------------------
# 2. Initialize system
# --------------------------------------------------

print("\n========== SYSTEM INFORMATION ==========\n")

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

print("\n========== INITIALIZING MODEL ==========\n")

pose_estimator = PoseEstimator(
    model_path=MODEL_PATH,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    keypoint_threshold=KEYPOINT_THRESHOLD,
    image_size=IMAGE_SIZE
)

tracker = MultiObjectTracker(
    max_distance=MAX_DISTANCE,
    max_missed=MAX_MISSED
)

processor = VideoProcessor(VIDEO_PATH)

fps_source = processor.fps

print("Video FPS:", fps_source)
print("Video resolution:", processor.width, "x", processor.height)

print("\n========== STARTING TEST ==========\n")


# --------------------------------------------------
# 3. Performance counters
# --------------------------------------------------

frame_count = 0

read_total = 0.0
yolo_total = 0.0
tracking_total = 0.0
display_total = 0.0
loop_total = 0.0

yolo_max = 0.0
loop_max = 0.0

start_time = time.perf_counter()


# --------------------------------------------------
# 4. Main test loop
# --------------------------------------------------

while True:

    loop_start = time.perf_counter()

    # ----------------------------------------------
    # Read frame
    # ----------------------------------------------

    read_start = time.perf_counter()

    frame = processor.read_frame()

    read_time = time.perf_counter() - read_start
    read_total += read_time

    if frame is None:
        break

    # ----------------------------------------------
    # YOLO Pose detection
    # ----------------------------------------------

    yolo_start = time.perf_counter()

    detections = pose_estimator.detect(frame)

    yolo_time = time.perf_counter() - yolo_start
    yolo_total += yolo_time
    yolo_max = max(yolo_max, yolo_time)

    # ----------------------------------------------
    # Multi-object tracking
    # ----------------------------------------------

    tracking_start = time.perf_counter()

    tracks = tracker.update(detections)

    tracking_time = time.perf_counter() - tracking_start
    tracking_total += tracking_time

    # ----------------------------------------------
    # Display
    # ----------------------------------------------

    display_start = time.perf_counter()

    if SHOW_VIDEO:

        output = frame.copy()

        for track in tracks:

            x, y, w, h = track["bbox"]
            track_id = track["id"]

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                f"ID: {track_id}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        output = cv2.resize(
            output,
            (DISPLAY_WIDTH, DISPLAY_HEIGHT)
        )

        cv2.imshow(WINDOW_NAME, output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    display_time = time.perf_counter() - display_start
    display_total += display_time

    # ----------------------------------------------
    # Total loop time
    # ----------------------------------------------

    loop_time = time.perf_counter() - loop_start
    loop_total += loop_time

    loop_max = max(loop_max, loop_time)

    frame_count += 1

    # ----------------------------------------------
    # Progress report every 60 frames
    # ----------------------------------------------

    if frame_count % 60 == 0:

        elapsed = time.perf_counter() - start_time

        processing_fps = frame_count / elapsed

        print(
            f"Frames: {frame_count} | "
            f"Processing FPS: {processing_fps:.2f} | "
            f"YOLO: {yolo_time * 1000:.1f} ms | "
            f"Tracking: {tracking_time * 1000:.1f} ms"
        )


# --------------------------------------------------
# 5. Final report
# --------------------------------------------------

total_elapsed = time.perf_counter() - start_time

cv2.destroyAllWindows()
processor.release()

print("\n========== PERFORMANCE REPORT ==========\n")

if frame_count > 0:

    print("Processed frames:", frame_count)
    print("Source FPS:", fps_source)
    print("Total elapsed time:", round(total_elapsed, 2), "seconds")

    print("\n--- Average time per frame ---")

    print(f"Video reading: {read_total / frame_count * 1000:.2f} ms")
    print(f"YOLO detection: {yolo_total / frame_count * 1000:.2f} ms")
    print(f"Tracking: {tracking_total / frame_count * 1000:.2f} ms")
    print(f"Display: {display_total / frame_count * 1000:.2f} ms")
    print(f"Total loop: {loop_total / frame_count * 1000:.2f} ms")

    print("\n--- Maximum times ---")

    print(f"YOLO maximum: {yolo_max * 1000:.2f} ms")
    print(f"Loop maximum: {loop_max * 1000:.2f} ms")

    print("\n--- Final performance ---")

    processing_fps = frame_count / total_elapsed

    print(f"Processing FPS: {processing_fps:.2f}")
    print(f"Source FPS: {fps_source:.2f}")

    if processing_fps >= fps_source:
        print("Result: The system can process the video in real time.")
    else:
        print("Result: The system is slower than real time.")

else:
    print("No frames were processed.")

print("\n========== TEST FINISHED ==========\n")
