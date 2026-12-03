import os
from collections import deque

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ----------------------------------
# Live webcam test for the emotion model
# Run with:  python emotion.py      (press Q to quit)
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.h5")

# Same order as backend.py and train.py
EMOTION_LABELS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

SMOOTHING_FRAMES = 10   # average the last N predictions to stop flicker
CROP_PADDING = 0.10     # same padding as backend.py

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

model = load_model(MODEL_PATH, compile=False)

INPUT_H, INPUT_W = model.input_shape[1:3]
CHANNELS = model.input_shape[-1]

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Unable to load Haar Cascade face detector.")


def crop_face(frame, x, y, w, h):

    pad_x = int(w * CROP_PADDING)
    pad_y = int(h * CROP_PADDING)

    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, frame.shape[1])
    y2 = min(y + h + pad_y, frame.shape[0])

    return frame[y1:y2, x1:x2]


def predict_probabilities(face_bgr):

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (INPUT_W, INPUT_H))

    if CHANNELS == 3:
        processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        processed = np.expand_dims(gray, axis=-1)

    processed = processed.astype("float32") / 255.0
    processed = np.expand_dims(processed, axis=0)

    return model.predict(processed, verbose=0)[0]


if __name__ == "__main__":

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam.")

    recent = deque(maxlen=SMOOTHING_FRAMES)

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read from webcam.")
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            recent.clear()

        else:
            # Use the largest face, like backend.py
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

            recent.append(
                predict_probabilities(crop_face(frame, x, y, w, h))
            )

            mean_probs = np.mean(recent, axis=0)
            index = int(np.argmax(mean_probs))

            label = (
                f"{EMOTION_LABELS[index]} "
                f"{mean_probs[index] * 100:.0f}%"
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            "Press Q to quit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        cv2.imshow("Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()

    cv2.destroyAllWindows()