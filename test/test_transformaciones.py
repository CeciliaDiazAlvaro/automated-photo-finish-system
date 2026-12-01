
import os
import cv2
import numpy as np


# ==================================================
# 1. CONFIGURATION
# ==================================================

CAMERA_INDEX = 0

# Same ROI used by SecuritySystem
ROI = (440, 160, 840, 560)

OUTPUT_DIR = "data/results/security_transformations"

MIN_AREA = 500

COLOR_RANGES = {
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


# ==================================================
# 2. SHAPE CLASSIFICATION
# ==================================================

def classify_shape(contour):

    area = cv2.contourArea(contour)

    if area < MIN_AREA:
        return "unknown", None

    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return "unknown", None

    epsilon = 0.02 * perimeter

    approx = cv2.approxPolyDP(
        contour,
        epsilon,
        True
    )

    vertices = len(approx)

    circularity = (
        4 * np.pi * area
    ) / (perimeter ** 2)

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    if hull_area == 0:
        return "unknown", approx

    solidity = area / hull_area

    if vertices == 3:
        shape = "triangle"

    elif circularity > 0.70:
        shape = "circle"

    elif vertices >= 8 and solidity < 0.85:
        shape = "cross"

    else:
        shape = "unknown"

    return shape, approx


# ==================================================
# 3. IMAGE DISPLAY HELPERS
# ==================================================

def add_title(image, title):

    output = image.copy()

    cv2.rectangle(
        output,
        (0, 0),
        (output.shape[1], 35),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return output


def resize_panel(image, width=480, height=270):

    return cv2.resize(
        image,
        (width, height)
    )


# ==================================================
# 4. MAIN FUNCTION
# ==================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise ValueError("Could not open camera.")

    # Request a resolution compatible with the ROI
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    x1, y1, x2, y2 = ROI

    print("Security transformation test started.")
    print("Place one colored card inside the ROI.")
    print("Press S to save all transformation images.")
    print("Press Q or ESC to exit.")

    try:

        while True:

            ret, frame = camera.read()

            if not ret:
                print("Could not read camera frame.")
                break

            frame_height, frame_width = frame.shape[:2]

            if x2 > frame_width or y2 > frame_height:
                raise ValueError(
                    f"ROI {ROI} does not fit camera resolution "
                    f"{frame_width}x{frame_height}."
                )

            # --------------------------------------------------
            # Stage 1: Original image
            # --------------------------------------------------

            original = frame.copy()

            cv2.rectangle(
                original,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            roi = frame[y1:y2, x1:x2].copy()

            # --------------------------------------------------
            # Stage 2: BGR to HSV
            # --------------------------------------------------

            hsv = cv2.cvtColor(
                roi,
                cv2.COLOR_BGR2HSV
            )

            h, s, v = cv2.split(hsv)

            hsv_display = np.hstack((h, s, v))

            # --------------------------------------------------
            # Stage 3: Color thresholding
            # --------------------------------------------------

            masks = {}

            for color, ranges in COLOR_RANGES.items():

                color_mask = np.zeros(
                    roi.shape[:2],
                    dtype=np.uint8
                )

                for lower, upper in ranges:

                    partial_mask = cv2.inRange(
                        hsv,
                        lower,
                        upper
                    )

                    color_mask = cv2.bitwise_or(
                        color_mask,
                        partial_mask
                    )

                masks[color] = color_mask

            # Find largest colored contour
            best_contour = None
            best_color = None
            best_area = 0
            best_mask = None

            for color, mask in masks.items():

                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                for contour in contours:

                    area = cv2.contourArea(contour)

                    if area > best_area and area >= MIN_AREA:

                        best_area = area
                        best_contour = contour
                        best_color = color
                        best_mask = mask

            # --------------------------------------------------
            # Stage 4: Selected binary mask
            # --------------------------------------------------

            selected_mask = (
                best_mask.copy()
                if best_mask is not None
                else np.zeros(roi.shape[:2], dtype=np.uint8)
            )

            # --------------------------------------------------
            # Stage 5: Contour extraction
            # --------------------------------------------------

            contour_image = roi.copy()

            shape = "no card"
            polygon = None

            if best_contour is not None:

                cv2.drawContours(
                    contour_image,
                    [best_contour],
                    -1,
                    (0, 255, 0),
                    3
                )

                # --------------------------------------------------
                # Stage 6: Polygon approximation and classification
                # --------------------------------------------------

                shape, polygon = classify_shape(best_contour)

                if polygon is not None:

                    cv2.polylines(
                        contour_image,
                        [polygon],
                        True,
                        (0, 0, 255),
                        3
                    )

                cv2.putText(
                    contour_image,
                    f"{best_color.upper()} - {shape.upper()}",
                    (10, contour_image.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            polygon_image = roi.copy()

            if best_contour is not None and polygon is not None:

                cv2.drawContours(
                    polygon_image,
                    [polygon],
                    -1,
                    (0, 0, 255),
                    3
                )

                for point in polygon:

                    px, py = point[0]

                    cv2.circle(
                        polygon_image,
                        (px, py),
                        5,
                        (0, 255, 0),
                        -1
                    )

                cv2.putText(
                    polygon_image,
                    f"{best_color.upper()} - {shape.upper()}",
                    (10, polygon_image.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            # --------------------------------------------------
            # Build threshold visualization
            # --------------------------------------------------

            threshold_panels = []

            for color in ["red", "yellow", "green", "blue"]:

                panel = cv2.cvtColor(
                    masks[color],
                    cv2.COLOR_GRAY2BGR
                )

                cv2.putText(
                    panel,
                    color.upper(),
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                threshold_panels.append(
                    cv2.resize(panel, (240, 120))
                )

            thresholds_display = np.vstack((
                np.hstack(threshold_panels[:2]),
                np.hstack(threshold_panels[2:])
            ))

            # --------------------------------------------------
            # Prepare six stages
            # --------------------------------------------------

            stages = {
                "01_original": add_title(
                    original,
                    "1. Original camera image"
                ),

                "02_hsv": add_title(
                    cv2.cvtColor(
                        hsv_display,
                        cv2.COLOR_GRAY2BGR
                    ),
                    "2. HSV channels: H | S | V"
                ),

                "03_thresholds": add_title(
                    thresholds_display,
                    "3. HSV color thresholds"
                ),

                "04_mask": add_title(
                    cv2.cvtColor(
                        selected_mask,
                        cv2.COLOR_GRAY2BGR
                    ),
                    "4. Binary mask"
                ),

                "05_contour": add_title(
                    contour_image,
                    "5. Contour extraction"
                ),

                "06_polygon": add_title(
                    polygon_image,
                    f"6. Polygon approximation: {shape}"
                )
            }

            # --------------------------------------------------
            # Build 3 x 2 overview
            # --------------------------------------------------

            panels = []

            for name, image in stages.items():

                panel = resize_panel(image)

                panels.append(panel)

            top_row = np.hstack(panels[:3])
            bottom_row = np.hstack(panels[3:])

            overview = np.vstack((
                top_row,
                bottom_row
            ))

            cv2.imshow(
                "Security Transformations",
                overview
            )

            key = cv2.waitKey(1) & 0xFF

            # --------------------------------------------------
            # Save all stages
            # --------------------------------------------------

            if key == ord("s"):

                for name, image in stages.items():

                    path = os.path.join(
                        OUTPUT_DIR,
                        f"{name}.png"
                    )

                    cv2.imwrite(
                        path,
                        image
                    )

                cv2.imwrite(
                    os.path.join(
                        OUTPUT_DIR,
                        "00_complete_overview.png"
                    ),
                    overview
                )

                print(
                    f"Images saved in: {OUTPUT_DIR}"
                )

            if key == ord("q") or key == 27:
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()


# ==================================================
# 5. PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
