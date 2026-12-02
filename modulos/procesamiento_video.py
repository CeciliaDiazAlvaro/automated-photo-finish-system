import cv2

class VideoProcessor:

    def __init__(self, video_path):
        """
        Clase destinada a la lectura y procesamiento del vídeo
        """
        #Abrimos el archivo de vídeo/cámara del ordenador
        self.video = cv2.VideoCapture(video_path)

        #Comrpobación del funcionamiento
        if not self.video.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        #PROPIEDADES DEL VÍDEO
        #Fotogramas por segundo
        self.fps = self.video.get(cv2.CAP_PROP_FPS)
        #Resolución
        self.width = int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        #Tamaño del vídeo
        self.total_frames = int( self.video.get(cv2.CAP_PROP_FRAME_COUNT))

        self.frame_number = 0

    def get_video_info(self):
        """
        Función para obtener un diccionario con todas la propiedades del vídeo
        """

        return {
            "FPS": self.fps,
            "Width": self.width,
            "Height": self.height,
            "Total frames": self.total_frames,
            "Duration (s)": (
                self.total_frames / self.fps
                if self.fps > 0 else None
            )
        }

    def read_frame(self):
        """
        Función para la lectura de los fotogramas
        """

        ret, frame = self.video.read()

        if not ret:
            return None

        self.frame_number += 1

        return frame

    def release(self):
        """
        Función para liberar los recursos una vez procesador el vídeo
        """
        self.video.release()
        cv2.destroyAllWindows()
