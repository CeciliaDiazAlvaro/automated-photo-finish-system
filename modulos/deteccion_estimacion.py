import cv2
import numpy as np
from ultralytics import YOLO

#Articulaciones para construir el esqueleto del corredor
SKELETON_CONNECTIONS = [
    (5, 6),  
    (5, 7),   
    (7, 9),   
    (6, 8),   
    (8, 10),   
    (5, 11),   
    (6, 12),   
    (11, 12),  
    (11, 13),  
    (13, 15), 
    (12, 14),  
    (14, 16)   
]

class PoseEstimator:

    def __init__(self,model_path="yolo26n-pose.pt",confidence_threshold=0.35, keypoint_threshold=0.30,image_size=640):

        #Cargar el archivo del modelo YOLO
        self.model = YOLO(model_path)
        #Confianza mínima paraaceptar una detección
        self.confidence_threshold = confidence_threshold
        #Confianza mínima para acetar un punto anatómico
        self.keypoint_threshold = keypoint_threshold
        #Tamaño de imágen 
        self.image_size = image_size

    def detect(self, frame):
        """
        Función que, tras recibir un fotograma del vídeo, devuelve a las personas detectadas junto con la información de sus posiciones y articulaciones
        """
        #Interfaz del modelo
        results = self.model.predict(source=frame, conf=self.confidence_threshold,imgsz=self.image_size, verbose=False)

        detections = []

        for result in results:
            #boxes:Cajas delimitadores
            #keypoints:Puntos anatómicos
            if result.boxes is None or result.keypoints is None:
                continue

            #Predicciones
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            keypoints = result.keypoints.data.cpu().numpy()

            for i in range(len(boxes)):

                #En COCO 0 corresponde con la persona
                if int(classes[i]) != 0:
                    continue

                x1, y1, x2, y2 = boxes[i]

                x = int(x1)
                y = int(y1)
                width = int(x2 - x1)
                height = int(y2 - y1)

            
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                #Diccionarios con los datos de las personas detectadas
                detection = {
                    "bbox": (x, y, width, height),
                    "centroid": (center_x, center_y),
                    "confidence": float(confidences[i]),
                    "class": "person",
                    "keypoints": keypoints[i].copy()
                }

                # Calcular la posición del torso
                detection["torso_position"] = self.get_torso_position(detection)

                detections.append(detection)
                
        return detections


    def get_torso_position(self, detection):
        """
        Función para detectar el torso del corredor. Punto que establece cuándo el individuo ha pasado realmente la meta
        """

        keypoints = detection["keypoints"]

        
        torso_indices = [5, 6, 11, 12]
        torso_points = keypoints[torso_indices]

    
        valid_points = torso_points[
            torso_points[:, 2] >= self.keypoint_threshold
        ]

        
        if len(valid_points) < 2:
            return None

        torso_x = np.mean(valid_points[:, 0])
        torso_y = np.mean(valid_points[:, 1])

        return int(torso_x), int(torso_y)


    def draw_detections(self, frame, detections):
        """
        Función para mostrar visualmente la información obtenida por el modelo
        """

        output = frame.copy()

        for detection in detections:

            x, y, width, height = detection["bbox"]

            keypoints = detection["keypoints"]

            confidence = detection["confidence"]

            # Draw bounding box
            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                (0, 180, 0),
                2
            )

            # Draw detection confidence
            label = f"Runner: {confidence:.2f}"

            cv2.putText(
                output,
                label,
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 180, 0),
                2
            )

            # Draw skeleton connections
            for point_a, point_b in SKELETON_CONNECTIONS:

                x1, y1, conf1 = keypoints[point_a]
                x2, y2, conf2 = keypoints[point_b]

                if (
                    conf1 >= self.keypoint_threshold
                    and conf2 >= self.keypoint_threshold
                ):

                    cv2.line(
                        output,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (255, 255, 0),
                        2
                    )

            # Draw individual keypoints
            for keypoint in keypoints:

                point_x, point_y, point_confidence = keypoint

                if point_confidence < self.keypoint_threshold:
                    continue

                cv2.circle(
                    output,
                    (int(point_x), int(point_y)),
                    4,
                    (0, 0, 255),
                    -1
                )

            # Calculate and draw torso center
            torso_position = self.get_torso_position(detection)

            if torso_position is not None:

                torso_x, torso_y = torso_position

                cv2.circle(
                    output,
                    (torso_x, torso_y),
                    8,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    output,
                    "Checkpoint",
                    (torso_x + 10, torso_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )

        return output
