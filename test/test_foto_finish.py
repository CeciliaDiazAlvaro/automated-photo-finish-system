
import os
import cv2
import numpy as np

from modulos.procesamiento_video import VideoProcessor


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    PROJECT_DIR, "data", "videos", "prueba.mp4"
)

RESULTS_DIR = os.path.join(
    PROJECT_DIR, "data", "results"
)

FINISH_X_RATIO = 0.1


# ==================================================
# 2. MAIN FUNCTION
# ==================================================

def main():

    processor = None

    try:

        # ------------------------------------------
        # Initialize video
        # ------------------------------------------

        processor = VideoProcessor(VIDEO_PATH)

        print("\nVideo information:")
        print(processor.get_video_info())

        if processor.fps <= 0:
            raise ValueError("Invalid video FPS.")

        # ------------------------------------------
        # Define finish line
        # ------------------------------------------

        finish_x = int(
            processor.width * FINISH_X_RATIO
        )

        print(f"\nFinish line position: {finish_x}")

        # ------------------------------------------
        # Prepare image storage
        # ------------------------------------------

        strips = []

        # ------------------------------------------
        # Read video and extract columns
        # ------------------------------------------

        print("\nExtracting image columns...")

        while True:

            frame = processor.read_frame()

            if frame is None:
                break

            strip_width = 5

            strip = frame[
                :,
                finish_x - strip_width // 2:
                finish_x + strip_width // 2 + 1
            ]

            strips.append(strip)

        print(f"Frames processed: {len(strips)}")

        # ------------------------------------------
        # Build photo-finish image
        # ------------------------------------------

        if len(strips) == 0:
            raise ValueError("No frames were extracted.")

        photo_finish = np.concatenate(
            strips,
            axis=1
        )

        # ------------------------------------------
        # Save result
        # ------------------------------------------

        os.makedirs(
            RESULTS_DIR,
            exist_ok=True
        )

        output_path = os.path.join(
            RESULTS_DIR,
            "photo_finish_test.png"
        )

        cv2.imwrite(
            output_path,
            photo_finish
        )

        print("\nPhoto-finish image generated.")
        print(f"Image dimensions: {photo_finish.shape}")
        print(f"Saved at: {output_path}")

        # ------------------------------------------
        # Display result
        # ------------------------------------------

        cv2.namedWindow(
            "Photo-Finish Test",
            cv2.WINDOW_NORMAL
        )

        cv2.imshow(
            "Photo-Finish Test",
            photo_finish
        )

        print("\nPress any key to close.")

        cv2.waitKey(0)

    finally:

        if processor is not None:
            processor.release()

        cv2.destroyAllWindows()


# ==================================================
# 3. PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
