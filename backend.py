import os
import base64

import cv2
import numpy as np

from flask import Flask, jsonify, request, send_from_directory
from tensorflow.keras.models import load_model
from music_database import get_song_recommendations
from itunes import enrich_songs

# ----------------------------------
# 1. Project configuration
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.h5")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")

# Optional: lets a React frontend on another port call this API.
# Only active if flask-cors is installed (pip install flask-cors).
try:
    from flask_cors import CORS

    CORS(app)
except ImportError:
    pass

# Alphabetical order = same order flow_from_directory uses in train.py
EMOTION_LABELS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# Settings for the server-side camera route (/scan-emotion)
WARMUP_FRAMES = 10
FRAMES_TO_AVERAGE = 8
MAX_ATTEMPTS = 40

# Settings shared by both routes
CROP_PADDING = 0.10
MAX_UPLOAD_FRAMES = 12

# ----------------------------------
# 2. Load CNN model
# ----------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at: {MODEL_PATH}"
    )

model = load_model(MODEL_PATH, compile=False)

print("CNN model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)

if model.output_shape[-1] != len(EMOTION_LABELS):
    raise ValueError(
        "Model must predict seven emotion classes."
    )

INPUT_H, INPUT_W = model.input_shape[1:3]
CHANNELS = model.input_shape[-1]

# ----------------------------------
# 3. Load face detector
# ----------------------------------

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise RuntimeError(
        "Unable to load Haar Cascade face detector."
    )

print("OpenCV face detector loaded successfully!")

# ----------------------------------
# 4. Test music database
# ----------------------------------

print("Testing music database...")

test_songs = get_song_recommendations("Neutral")

if not test_songs:
    raise RuntimeError(
        "Music database returned no songs for Neutral."
    )

print("Music database loaded successfully!")
print("Test songs available:", len(test_songs))


# ----------------------------------
# 5. Helpers
# ----------------------------------

def predict_probabilities(face_bgr):

    gray_face = cv2.cvtColor(
        face_bgr,
        cv2.COLOR_BGR2GRAY
    )

    gray_face = cv2.resize(
        gray_face,
        (INPUT_W, INPUT_H)
    )

    if CHANNELS == 3:
        processed_face = cv2.cvtColor(
            gray_face,
            cv2.COLOR_GRAY2RGB
        )

    elif CHANNELS == 1:
        processed_face = np.expand_dims(
            gray_face,
            axis=-1
        )

    else:
        raise ValueError(
            "Unsupported model input channels."
        )

    processed_face = (
        processed_face.astype("float32") / 255.0
    )

    processed_face = np.expand_dims(
        processed_face,
        axis=0
    )

    return model.predict(
        processed_face,
        verbose=0
    )[0]


def crop_face(frame, x, y, w, h):

    pad_x = int(w * CROP_PADDING)
    pad_y = int(h * CROP_PADDING)

    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, frame.shape[1])
    y2 = min(y + h + pad_y, frame.shape[0])

    return frame[y1:y2, x1:x2]


def probabilities_from_frame(frame):
    """Return emotion probabilities for the largest face, or None."""

    gray_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    return predict_probabilities(
        crop_face(frame, x, y, w, h)
    )


def summarize(all_probabilities):
    """Average the predictions and return (emotion, confidence)."""

    mean_probabilities = np.mean(
        all_probabilities,
        axis=0
    )

    index = int(np.argmax(mean_probabilities))

    return (
        EMOTION_LABELS[index],
        float(mean_probabilities[index] * 100)
    )


def no_face_response():

    return jsonify({
        "message": "No face detected. Please try again.",
        "emotion": None,
        "confidence": 0,
        "songs": []
    })


# ----------------------------------
# 6. Pages and app files
# ----------------------------------

@app.route("/")
def home():

    return send_from_directory(
        BASE_DIR,
        "index.html"
    )


@app.route("/sw.js")
def service_worker():

    # Served from the site root so it can control the whole app
    response = send_from_directory(STATIC_DIR, "sw.js")
    response.headers["Service-Worker-Allowed"] = "/"
    response.headers["Cache-Control"] = "no-cache"

    return response


# ----------------------------------
# 7. Emotion detection API (browser camera)
# ----------------------------------

@app.route("/analyze", methods=["POST"])
def analyze():

    print("\nNew analyze request received!")

    data = request.get_json(silent=True) or {}
    images = data.get("frames", [])

    if not images:
        return jsonify({
            "error": "No camera frames received."
        }), 400

    all_probabilities = []

    for item in images[:MAX_UPLOAD_FRAMES]:

        try:
            encoded = str(item).split(",", 1)[-1]

            buffer = np.frombuffer(
                base64.b64decode(encoded),
                dtype=np.uint8
            )

            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

        except Exception:
            continue

        if frame is None:
            continue

        probabilities = probabilities_from_frame(frame)

        if probabilities is not None:
            all_probabilities.append(probabilities)

    if not all_probabilities:

        print("No face detected.")

        return no_face_response()

    detected_emotion, confidence = summarize(all_probabilities)

    print("Frames with a face:", len(all_probabilities))
    print("Detected emotion:", detected_emotion)
    print("Confidence:", round(confidence, 2))

    songs = enrich_songs(
        get_song_recommendations(detected_emotion)
    )

    print("Songs returned:", len(songs))

    return jsonify({
        "emotion": detected_emotion,
        "confidence": round(confidence, 2),
        "songs": songs
    })


# ----------------------------------
# 8. Emotion detection API (server-side camera)
#    Used by test_api.py
# ----------------------------------

@app.route("/scan-emotion", methods=["GET"])
def scan_emotion():

    print("\nNew emotion detection request received!")

    # CAP_DSHOW opens the webcam much faster on Windows
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():

        camera.release()

        print("ERROR: Webcam could not be opened.")

        return jsonify({
            "error": "Unable to access webcam."
        }), 500

    try:

        # Warm-up: let the camera adjust exposure
        for _ in range(WARMUP_FRAMES):
            camera.read()

        all_probabilities = []
        attempts = 0

        while (
            len(all_probabilities) < FRAMES_TO_AVERAGE
            and attempts < MAX_ATTEMPTS
        ):

            attempts += 1

            success, frame = camera.read()

            if not success:
                continue

            probabilities = probabilities_from_frame(frame)

            if probabilities is not None:
                all_probabilities.append(probabilities)

        if not all_probabilities:

            print("No face detected.")

            return no_face_response()

        detected_emotion, confidence = summarize(all_probabilities)

        print("Frames used:", len(all_probabilities))
        print("Detected emotion:", detected_emotion)
        print("Confidence:", round(confidence, 2))

        songs = enrich_songs(
            get_song_recommendations(detected_emotion)
        )

        print("Songs returned:", len(songs))

        return jsonify({
            "emotion": detected_emotion,
            "confidence": round(confidence, 2),
            "songs": songs
        })

    except Exception as error:

        print("Detection error:", repr(error))

        return jsonify({
            "error": str(error),
            "emotion": None,
            "confidence": 0,
            "songs": []
        }), 500

    finally:

        camera.release()


# ----------------------------------
# 9. Run Flask application
# ----------------------------------

if __name__ == "__main__":

    print("\nStarting Emotion-Based Music Recommender...")

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False
    )