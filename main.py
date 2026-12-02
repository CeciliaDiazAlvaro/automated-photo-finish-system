
import os
import cv2
import numpy as np

from modulos.procesamiento_video import VideoProcessor
from modulos.deteccion_estimacion import PoseEstimator
from modulos.tracking_multiobjeto import MultiObjectTracker
from modulos.deteccion_llegada import FinishLineDetector
from modulos.identificacion_corredores import RunnerIdentifier
from modulos.seguridad import SecuritySystem


#CONSTANTES DE CONFIGURACIÓN

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(PROJECT_DIR, "data", "videos", "demo.mp4")

MODEL_PATH = os.path.join(PROJECT_DIR, "yolo26n-pose.pt")

CALIBRATION_PATH = os.path.join(PROJECT_DIR, "data", "calibration_parameters.npz")


USE_CALIBRATION = False

SECURITY_MODE = "camera"  # "camera" or "video"
SECURITY_CAMERA_INDEX = 0
SECURITY_WINDOW_NAME = "Security Camera"

FINISH_X_RATIO = 0.77

STRIP_WIDTH = 4

PHOTO_FINISH_PATH = os.path.join( PROJECT_DIR,"data", "results","photo_finish.png")

#Parámetros del tracking
MAX_DISTANCE = 150
MAX_MISSED = 10
DISTANCE_WEIGHT = 0.7
IOU_WEIGHT = 0.3

WINDOW_NAME = "Automated Photo-Finish System"
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720



def load_calibration():
    """
    Función para cargar los parámetros de calibración obtenidos con el script de calibración
    """

    if not os.path.exists(CALIBRATION_PATH):
        raise FileNotFoundError(f"Calibration file not found: {CALIBRATION_PATH}")

    data = np.load(CALIBRATION_PATH)

    intrinsics = data["intrinsics"]
    dist_coeffs = data["dist_coeffs"]

    data.close()

    return intrinsics, dist_coeffs


def generate_photo_finish(strips, finish_order):
    """
    Función para generar la foto-finish
    """

    if len(strips) == 0:
        print("No image strips available.")
        return

    photo_finish = np.concatenate(strips,axis=1)

    image_height, image_width = photo_finish.shape[:2]

    print("\nGenerating photo-finish...")
    print(f"Image dimensions: {image_width} x {image_height}")
    marker_colors = [
        (200, 120, 50),
        (80, 180, 80),
        (0, 140, 255),
        (180, 80, 180),
        (50, 200, 220)
    ]


    for index, runner in enumerate(finish_order):

        marker_x = int(round((runner["frame"] - 1) * STRIP_WIDTH+ STRIP_WIDTH // 2))

        marker_x = max(0, min(marker_x, image_width - 1))

        color = marker_colors[index % len(marker_colors)]

        cv2.line( photo_finish,(marker_x, 0),(marker_x, image_height - 1),color, 2)

        identity = runner.get("identity")

        if identity is not None:
            runner_name = identity
        else:
            runner_name = f"RUNNER {runner['id']}"

        label = ( f"{runner_name} " f"- {runner['time']:.3f}s" )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        (text_width, text_height), _ = cv2.getTextSize(label,font,font_scale,thickness )
        text_x = marker_x - text_width // 2

        text_x = max(5,min(text_x, image_width - text_width - 5))

        text_y = 30 + index * 40
        cv2.rectangle(photo_finish,(text_x - 5, text_y - text_height - 7),(text_x + text_width + 5, text_y + 7),(0, 0, 0),-1)

        cv2.putText(photo_finish,label,(text_x, text_y), font,font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    os.makedirs(os.path.dirname(PHOTO_FINISH_PATH),exist_ok=True)

    success = cv2.imwrite(PHOTO_FINISH_PATH,photo_finish)

    if not success:
        raise IOError("Could not save photo-finish image.")

    print(f"Photo-finish saved at: {PHOTO_FINISH_PATH}")
    print("\nPhoto-finish generated and saved.")


def main():
    """
    Función que reune el flujo de ejecució del programa
    """

    processor = None
    security_camera = None

    finish_detector = FinishLineDetector()

    strips = []

    try:
        #Proceso de seguridas
        security = SecuritySystem()

        if SECURITY_MODE == "camera":

            security_camera = cv2.VideoCapture(SECURITY_CAMERA_INDEX,cv2.CAP_DSHOW)

            if not security_camera.isOpened():
                raise ValueError("Could not open security camera.")
            cv2.namedWindow(SECURITY_WINDOW_NAME, cv2.WINDOW_NORMAL)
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
                ret, security_frame = security_camera.read()

                if not ret:
                    raise ValueError("Could not read from security camera.")

                security_output = security.update(security_frame )

                cv2.imshow( SECURITY_WINDOW_NAME,security_output )

            else:

                # Read main video for security
                frame = processor.read_frame()

                if frame is None:
                    print("End of video during security check.")
                    break

                security_output = security.update(frame)

                cv2.imshow(WINDOW_NAME,security_output)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                print("Program interrupted by user.")
                return

        if not security.access_granted:

            print("Security authorization not granted.")
            return

        print("\nACCESS GRANTED.")
        print("Starting main video processing...")

        if security_camera is not None:

            security_camera.release()
            security_camera = None

            cv2.destroyWindow(SECURITY_WINDOW_NAME )

        #Inicio del vídeo
        if processor is None:

            processor = VideoProcessor(VIDEO_PATH)

            print("\nVideo information:")
            print(processor.get_video_info())

        if processor.fps <= 0:
            raise ValueError("Invalid video FPS.")

        finish_x = int(processor.width * FINISH_X_RATIO)

        print(f"\nFinish line position: {finish_x}")

        intrinsics = None
        dist_coeffs = None

        if USE_CALIBRATION:

            intrinsics, dist_coeffs = load_calibration()

            print("Camera calibration loaded.")

        else:

            print("Camera calibration disabled.")

        #Modelo YOLO
        pose_estimator = PoseEstimator( model_path=MODEL_PATH )

        #Identificador de la demostración
        runner_identifier = RunnerIdentifier()

        print("Runner identification initialized.")

        tracker = MultiObjectTracker(max_distance=MAX_DISTANCE, max_missed=MAX_MISSED, distance_weight=DISTANCE_WEIGHT,iou_weight=IOU_WEIGHT )

        #Visualización
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow( WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

        print("\nStarting tracking...")
        print("Press 'q' or ESC to exit.")

        while True:

            frame = processor.read_frame()

            if frame is None:

                print("End of video.")
                break

            if USE_CALIBRATION:
                frame = cv2.undistort(frame, intrinsics,dist_coeffs )

            strip_x1 = finish_x - STRIP_WIDTH // 2
            strip_x2 = strip_x1 + STRIP_WIDTH

            strip = frame[:,strip_x1:strip_x2].copy()
            strips.append(strip)

            detections = pose_estimator.detect(frame)

            for detection in detections:

                identity, identity_score = ( runner_identifier.identify(frame,detection))

                detection["identity"] = identity
                detection["identity_score"] = identity_score

            tracks = tracker.update(detections)

            new_finishers = finish_detector.update(tracks, finish_x, processor.frame_number, processor.fps)

            for runner in new_finishers:
                identity = runner.get("identity")

                if identity is not None:
                    runner_name = identity
                else:
                    runner_name = f"Runner {runner['id']}"
                print(f"{runner_name} finished "f"at {runner['time']:.3f} seconds.")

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

                cv2.rectangle(output, (int(x), int(y)), (int(x + width), int(y + height)), color, 2 )

                if identity is not None:
                    label = identity
                else:
                    label = f"RUNNER {track_id}"

                if not detected:
                    label += f" ({missed_frames})"

                cv2.putText(output,label,(int(x), max(25, int(y) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2 )
                torso = track["torso_position"]

                if detected and torso is not None:

                    torso_x, torso_y = torso

                    cv2.circle( output, (int(torso_x), int(torso_y)), 15, (0, 0, 255), -1 )

            cv2.rectangle(output, (10, 38), (340, 88), (0, 0, 0), -1 )

            cv2.putText(output,f"Active tracks: {len(tracks)}",(22, 73), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3 )
            cv2.rectangle(output, (10, 98), (370, 148),(0, 0, 0),-1 )
            cv2.putText( output, f"Finished runners: {len(finish_detector.finish_order)}",(22, 133), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3 )

            display_frame = cv2.resize(output, (DISPLAY_WIDTH, DISPLAY_HEIGHT) )
            display_finish_x = int(finish_x * DISPLAY_WIDTH / processor.width )

            cv2.line(display_frame,(display_finish_x, 0),(display_finish_x, DISPLAY_HEIGHT), (0, 0, 255),2 )
            cv2.imshow( WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:
        #Liberar descursos
        if processor is not None:
            processor.release()

        if security_camera is not None:
            security_camera.release()

        cv2.destroyAllWindows()

    generate_photo_finish(strips,finish_detector.finish_order)

    #Visualizar resultados
    print("\nProcessing finished.")
    print("\nFINAL FINISH ORDER")
    print("-------------------------")

    result_screen = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3),dtype=np.uint8)

    cv2.putText(result_screen,"FINISH ORDER", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3 )

    for index, runner in enumerate( finish_detector.finish_order):

        identity = runner.get("identity")

        if identity is not None:
            runner_name = identity
        else:
            runner_name = f"Runner {runner['id']}"

        text = ( f"{index + 1}. {runner_name} "
                 f"- {runner['time']:.3f} s" )

        cv2.putText( result_screen,text, (60, 180 + index * 65),cv2.FONT_HERSHEY_SIMPLEX, 1.2,(200, 120, 50), 3,cv2.LINE_AA )

        print(f"{index + 1}. {runner_name} "
            f": {runner['time']:.4f} s")

    cv2.imshow( WINDOW_NAME, result_screen )

    print("\nPress any key to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
