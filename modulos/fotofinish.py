
import cv2
import numpy as np
import os


class PhotoFinish:

    def __init__(self):
        """
        Clase necesaria para generar la imagen final a partir de los fotogramas del vídeo
        Extrae una columna vertical de píxeles de cada fotograma y las une horizontalmente
        """
        self.strips = []
        self.frame_numbers = []

    def add_frame(self, frame, finish_x, frame_number):
        """
        Función para extraer y almacenar una columna vertical de cada fotograma
        """

        if finish_x < 0 or finish_x >= frame.shape[1]:
            return
        strip = frame[:, finish_x:finish_x + 1].copy()
        self.strips.append(strip)
        self.frame_numbers.append(frame_number)

    def generate(self):
        """
        Función encargada de construir la imagen foto-finish uniendo todas las columnas almacenadas
        """

        if not self.strips:
            return None

        return np.concatenate( self.strips, axis=1 )

    
    def generate_interval(self, start_frame, end_frame):
        """
        Función que genera la unión de las columnas correspondientes a un intervalo concreto de tiempo
        """

        selected_strips = [strip for strip, frame_number in zip( self.strips, self.frame_numbers ) if start_frame <= frame_number <= end_frame ]

        if not selected_strips:
            return None

        return np.concatenate( selected_strips, axis=1)

