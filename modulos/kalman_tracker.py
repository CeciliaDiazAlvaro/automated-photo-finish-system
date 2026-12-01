
import cv2
import numpy as np


class KalmanTracker:

    def __init__(self, initial_x, initial_y):

        #Vector de estado [x,y, vx, vy]
        self.kalman = cv2.KalmanFilter(4, 2)

        #Matriz de  transición de estado
        self.kalman.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # Matriz de observación
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        # Incertidumbre del modelo de movimiento
        self.kalman.processNoiseCov = np.eye(
            4,
            dtype=np.float32
        ) * 0.01

        self.kalman.measurementNoiseCov = np.eye(
            2,
            dtype=np.float32
        ) * 5.0


        self.kalman.errorCovPost = np.eye(
            4,
            dtype=np.float32
        )

        self.kalman.statePost = np.array([
            [initial_x],
            [initial_y],
            [0],
            [0]
        ], dtype=np.float32)

    def predict(self):
        """
        Función que, usando el estado anterior y el modelo de moviento, estima la posición actual
        """
        prediction = self.kalman.predict()

        predicted_x = float(prediction[0, 0])
        predicted_y = float(prediction[1, 0])

        return predicted_x, predicted_y

    def correct(self, measured_x, measured_y):
        """
        Función para incorporar la nueva posición observada por el modelo YOLO y ajustar la estimación
        """

        measurement = np.array([
            [measured_x],
            [measured_y]
        ], dtype=np.float32)

        corrected = self.kalman.correct(measurement)

        corrected_x = float(corrected[0, 0])
        corrected_y = float(corrected[1, 0])

        return corrected_x, corrected_y
