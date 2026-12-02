
import cv2
import numpy as np
"""
Módulo creado específicamente para la demostración
Actualmente está muy restringido a los casos concretos que se tratan
Pendiente de mejora en posible ampliación del proyecto en el futuro
"""
DEMO_RUNNER_PROFILES = {
    "Cecilia": {"colors": { "pink": { "lower": [140, 50, 40], "upper": [179, 255, 255] }}},
    "Fer": { "colors": { "blue": {  "lower": [90, 50, 40],"upper": [135, 255, 255] }}}
    }


class RunnerIdentifier:

    def __init__(self,runner_profiles=None, minimum_color_ratio=0.025,minimum_color_difference=0.015):
        """
        Clase para identificar corredores según ciertas características especificadas por el usuario
        """

        self.runner_profiles = runner_profiles or DEMO_RUNNER_PROFILES

        self.minimum_color_ratio = minimum_color_ratio
        self.minimum_color_difference = minimum_color_difference

    def add_runner(self, name, colors):
        """
        Función básica para identificar nuevos corredores en base al color de su camiseta
        """

        self.runner_profiles[name] = {"colors": colors}

    def get_torso_region(self, frame, detection):
        """
        Función para la extracción de la zona de torso
        Consideramos esta la zona de interés por ser la camiseta el elemento más vistoso
        Usamos la implementación del modelo YOLO
        """

        image_height, image_width = frame.shape[:2]

        bbox = detection.get("bbox")
        keypoints = detection.get("keypoints")

        if bbox is not None:
            x, y, width, height = map(float, bbox)
        else:
            x, y, width, height = 0, 0, image_width, image_height

        if keypoints is not None:
            keypoints = np.asarray(keypoints)
        else:
            keypoints = np.empty((0, 3))

        valid_pose = ( keypoints.ndim == 2 and keypoints.shape[0] >= 13 and keypoints.shape[1] >= 3 )

        if valid_pose:
            shoulders = keypoints[[5, 6]]
            hips = keypoints[[11, 12]]
            valid_shoulders = shoulders[shoulders[:, 2] >= 0.25 ]
            valid_hips = hips[hips[:, 2] >= 0.25]

        else:
            valid_shoulders = np.empty((0, 3))
            valid_hips = np.empty((0, 3))

        if ( len(valid_shoulders) > 0 and len(valid_hips) > 0):

            top_y = np.mean(valid_shoulders[:, 1])
            bottom_y = np.mean(valid_hips[:, 1])
            center_x = np.mean( np.concatenate( [valid_shoulders[:, 0], valid_hips[:, 0]]))

            if bottom_y > top_y:

                torso_width = max( width * 0.45,  24 )

                x1 = int(center_x - torso_width / 2)
                x2 = int(center_x + torso_width / 2)

                y1 = int( top_y + (bottom_y - top_y) * 0.05 )
                y2 = int( bottom_y - (bottom_y - top_y) * 0.05  )

            else:
                x1 = x2 = y1 = y2 = 0

        else:
            x1 = x2 = y1 = y2 = 0


        if x2 <= x1 or y2 <= y1:

            x1 = int(x + width * 0.20)
            x2 = int(x + width * 0.80)

            y1 = int(y + height * 0.22)
            y2 = int(y + height * 0.65)

        x1 = max(0, min(x1, image_width))
        x2 = max(0, min(x2, image_width))

        y1 = max(0, min(y1, image_height))
        y2 = max(0, min(y2, image_height))

        if x2 <= x1 or y2 <= y1:
            return None

        return frame[y1:y2, x1:x2]



    def calculate_color_ratio(self, hsv, colors):
        """
        Calculates the proportion of torso pixels matching the specified colors.
        """

        combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for color in colors.values():

            lower = np.array(color["lower"], dtype=np.uint8)
            upper = np.array(color["upper"], dtype=np.uint8)

            mask = cv2.inRange(hsv, lower, upper)

            combined_mask = cv2.bitwise_or(combined_mask, mask)

        return np.count_nonzero(combined_mask) / combined_mask.size


    def identify(self, frame, detection):
        """
        Función de identificación
        Basada en la proporción del torso cubierta por el color de identificación especificado
        """

        torso = self.get_torso_region( frame,detection )

        if torso is None or torso.size == 0:
            return None, 0.0

        hsv = cv2.cvtColor( torso, cv2.COLOR_BGR2HSV )
        scores = {}

        for name, profile in self.runner_profiles.items():

            colors = profile.get("colors", [])
            if not colors:
                continue

            score = self.calculate_color_ratio(hsv, colors )
            scores[name] = score

        if not scores:
            return None, 0.0

        sorted_scores = sorted( scores.items(), key=lambda item: item[1], reverse=True )
        best_name, best_score = sorted_scores[0]
        second_score = ( sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0 )

        confidence = best_score - second_score
        if best_score < self.minimum_color_ratio:
            return None, 0.0

        if confidence < self.minimum_color_difference:
            return None, 0.0

        return best_name, confidence
