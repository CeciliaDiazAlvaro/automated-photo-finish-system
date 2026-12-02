
import numpy as np
from scipy.optimize import linear_sum_assignment

from modulos.kalman_tracker import KalmanTracker


"""
Sección de constantes necesaria para identificación de los corredores de la demo
Realmente es un adicional al flujo principal del proyecto
"""

RUNNER_IDENTITIES = {"Cecilia": {"detection_label": "Cecilia" }, "Fer": { "detection_label": "Fer" }}
MIN_IDENTITY_VOTES = 2
MIN_IDENTITY_SCORE = 0.08
MIN_IDENTITY_MARGIN = 0.02



class Track:

    def __init__(self, track_id, detection):
        """
        Clase para el almacenamiento y actualización de la información de cada corredor individual
        """
        self.id = track_id
        self.bbox = detection["bbox"]
        cx, cy = detection["centroid"]
        self.x = float(cx)
        self.y = float(cy)

        self.keypoints = detection["keypoints"].copy()
        self.torso_position = detection["torso_position"]

        self.kalman = KalmanTracker(self.x, self.y)

        self.missed_frames = 0
        self.detected = True

        self.identity = None

        self.identity_scores = { runner: 0.0 for runner in RUNNER_IDENTITIES }
        self.identity_votes = {  runner: 0 for runner in RUNNER_IDENTITIES }

        self.update_identity(detection)

    def update_identity(self, detection):
        """
        Función para poder actualizar la información del corredor al volver a ser detectado en un nuevo fotograma del vídeo
        """

        detection_identity = detection.get("identity")
        score = detection.get("identity_score", 0.0)

        if score <= 0:
            return
        runner_id = None

        for runner, configuration in RUNNER_IDENTITIES.items():

            if configuration["detection_label"] == detection_identity:
                runner_id = runner
                break

        if runner_id is None:
            return

        self.identity_scores[runner_id] += score
        self.identity_votes[runner_id] += 1

        if self.identity is not None:
            return

        current_score = self.identity_scores[runner_id]
        current_votes = self.identity_votes[runner_id]
        other_scores = [ value for other_runner, value in self.identity_scores.items() if other_runner != runner_id ]
        highest_other_score = max(other_scores, default=0.0)

        enough_votes = (current_votes >= MIN_IDENTITY_VOTES)
        strong_enough = ( current_score >= MIN_IDENTITY_SCORE)

        clear_difference = (current_score - highest_other_score  >= MIN_IDENTITY_MARGIN )

        if ( enough_votes and strong_enough and clear_difference ):
            self.identity = ( RUNNER_IDENTITIES[runner_id]["detection_label"] )


class MultiObjectTracker:

    def __init__( self, max_distance=80, max_missed=10, distance_weight=0.7, iou_weight=0.3 ):
        """
        Clase encargada del seguimiento simultáneo de todos los corredores presentes en el vídeo
        """

        self.max_distance = max_distance
        self.max_missed = max_missed

        self.distance_weight = distance_weight
        self.iou_weight = iou_weight

        self.tracks = {}

        self.next_id = 1

    @staticmethod
    def calculate_iou(box_a, box_b):
        """
        Función para medir cuánto se solapan dos bounding boxes
        """

        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b

        x1 = max(ax, bx)
        y1 = max(ay, by)

        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection_width = max(0, x2 - x1)
        intersection_height = max(0, y2 - y1)

        intersection_area = (intersection_width * intersection_height )

        area_a = max(0, aw) * max(0, ah)
        area_b = max(0, bw) * max(0, bh)

        union_area = area_a + area_b - intersection_area

        if union_area == 0:
            return 0.0

        return intersection_area / union_area

    @staticmethod
    def move_bbox(bbox, dx, dy):
        """
        Función para desplazar la bounding box de un corredor a su nueva posición
        """

        x, y, width, height = bbox
        return (int(round(x + dx)), int(round(y + dy)), width, height)


    def update(self, detections):
        """
        Función encargada de actualizar el seguimiento de todos los corredores en cada fotograma del vídeo
        """

        track_ids = list(self.tracks.keys())

        predictions = {}
        predicted_boxes = {}

        for track_id in track_ids:
            track = self.tracks[track_id]
            predicted_x, predicted_y = track.kalman.predict()
            predictions[track_id] = (predicted_x, predicted_y )

            dx = predicted_x - track.x
            dy = predicted_y - track.y

            predicted_boxes[track_id] = self.move_bbox( track.bbox, dx,dy )
            track.detected = False

        num_tracks = len(track_ids)
        num_detections = len(detections)

        assigned_tracks = set()
        assigned_detections = set()

        if num_tracks > 0 and num_detections > 0:
            invalid_cost = 1e6
            cost_matrix = np.full( (num_tracks, num_detections),  invalid_cost, dtype=float )

            for row, track_id in enumerate(track_ids):

                pred_x, pred_y = predictions[track_id]
                predicted_bbox = predicted_boxes[track_id]

                for col, detection in enumerate(detections):

                    cx, cy = detection["centroid"]
                    distance = np.sqrt( (pred_x - cx) ** 2 + (pred_y - cy) ** 2 )
                    if distance > self.max_distance:
                        continue

                    normalized_distance = ( distance / self.max_distance )

                    iou = self.calculate_iou( predicted_bbox, detection["bbox"])

                    cost = (self.distance_weight * normalized_distance + self.iou_weight * (1.0 - iou) )
                    cost_matrix[row, col] = cost

            assigned_rows, assigned_cols = linear_sum_assignment( cost_matrix )

            for row, col in zip(assigned_rows, assigned_cols):

                if cost_matrix[row, col] >= invalid_cost:
                    continue

                track_id = track_ids[row]
                track = self.tracks[track_id]
                detection = detections[col]

                cx, cy = detection["centroid"]
                corrected_x, corrected_y = track.kalman.correct( float(cx), float(cy) )

                track.x = corrected_x
                track.y = corrected_y
                track.bbox = detection["bbox"]
                track.keypoints = detection["keypoints"].copy()
                track.torso_position = detection["torso_position"]
                track.update_identity(detection)
                track.missed_frames = 0
                track.detected = True

                assigned_tracks.add(track_id)
                assigned_detections.add(col)

        for track_id in track_ids:

            if track_id not in assigned_tracks:

                track = self.tracks[track_id]

                predicted_x, predicted_y = predictions[track_id]

                dx = predicted_x - track.x
                dy = predicted_y - track.y

                track.bbox = self.move_bbox(track.bbox,dx, dy )

                track.x = predicted_x
                track.y = predicted_y

                track.missed_frames += 1

        for detection_index, detection in enumerate(detections):

            if detection_index not in assigned_detections:

                new_track = Track(self.next_id, detection )
                self.tracks[self.next_id] = new_track
                self.next_id += 1

        lost_tracks = [ track_id for track_id, track in self.tracks.items() if track.missed_frames > self.max_missed ]

        for track_id in lost_tracks:
            del self.tracks[track_id]

        results = []

        for track in self.tracks.values():

            results.append({
                "id": track.id,
                "identity": track.identity,
                "identity_scores": track.identity_scores.copy(),
                "identity_votes": track.identity_votes.copy(),
                "bbox": track.bbox,
                "centroid": (track.x, track.y),
                "keypoints": track.keypoints,
                "torso_position": track.torso_position,
                "detected": track.detected,
                "missed_frames": track.missed_frames
            })

        return results
