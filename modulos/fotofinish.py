
import cv2
import numpy as np
import os


class PhotoFinish:

    def __init__(self):
        self.strips = []
        self.frame_numbers = []

    def add_frame(self, frame, finish_x, frame_number):

        if finish_x < 0 or finish_x >= frame.shape[1]:
            return

        strip = frame[:, finish_x:finish_x + 1].copy()

        self.strips.append(strip)
        self.frame_numbers.append(frame_number)

    def generate(self):

        if not self.strips:
            return None

        return np.concatenate(
            self.strips,
            axis=1
        )

    
    def generate_interval(self, start_frame, end_frame):

        selected_strips = [
            strip
            for strip, frame_number in zip(
                self.strips,
                self.frame_numbers
            )
            if start_frame <= frame_number <= end_frame
        ]

        if not selected_strips:
            return None

        return np.concatenate(
            selected_strips,
            axis=1
        )

