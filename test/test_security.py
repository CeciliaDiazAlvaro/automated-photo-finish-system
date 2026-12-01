
import cv2

from modulos.seguridad import SecuritySystem

security = SecuritySystem()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise ValueError("Could not open camera.")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        output = security.update(frame)

        cv2.imshow("Security System Test", output)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        if key == ord("r"):
            security.reset()

finally:
    cap.release()
    cv2.destroyAllWindows()
