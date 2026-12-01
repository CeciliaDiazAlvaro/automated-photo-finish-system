class FinishLineDetector:

    def __init__(self):

        #última posición observada de cada corredor con su correspondiente fotograma
        self.previous_positions = {}
        #Guardar la clasificación 
        self.finished_runners = set()
        self.finish_order = []

    def update(self, tracks, finish_x, frame_number, fps):

        new_finishers = []

        for track in tracks:

            track_id = track["id"]

            torso_position = track["torso_position"]
            detected = track["detected"]

            if not detected or torso_position is None:
                continue

            torso_x, torso_y = torso_position

            if track_id in self.finished_runners:
                continue

            if not detected:
                continue

            if track_id in self.previous_positions:

                previous_x, previous_frame = (
                    self.previous_positions[track_id]
                )
                
                crossed_finish = (
                    previous_x < finish_x
                    and torso_x >= finish_x
                )
                """
                crossed_finish = (
                    previous_x > finish_x
                    and torso_x <= finish_x
                )
                """

                if crossed_finish:

                    #Estimación de la posición y frame de llegada
                    alpha = (
                        (finish_x - previous_x)
                        / (torso_x - previous_x)
                    )

                    crossing_frame = (
                        previous_frame
                        + alpha * (frame_number - previous_frame)
                    )

                    # Convert crossing frame into video time
                    crossing_time = crossing_frame / fps

                    self.finished_runners.add(track_id)

                    finish_record = {
                        "id": track_id,
                        "frame": crossing_frame,
                        "time": crossing_time,
                        "x": finish_x
                    }

                    self.finish_order.append(finish_record)

                    # Sort runners by estimated crossing time
                    self.finish_order.sort(
                        key=lambda runner: runner["time"]
                    )

                    new_finishers.append(finish_record)

            # Update the last observed position and frame
            self.previous_positions[track_id] = (
                torso_x,
                frame_number
            )

        return new_finishers
