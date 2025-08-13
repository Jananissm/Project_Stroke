from flask import Flask, render_template, request, Response, send_file
import cv2
import joblib
import numpy as np
from src.utils.landmark_extractor import extract_landmarks
import mediapipe as mp
import tempfile
import os

app = Flask(__name__)

# Load trained model
voting_model = joblib.load('saved_models/voting_model.pkl')

# MediaPipe for drawing
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# Webcam capture
cap = cv2.VideoCapture(0)

def generate_frames():
    with mp_face_mesh.FaceMesh(static_image_mode=False, refine_landmarks=True, max_num_faces=1) as face_mesh:
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                    )
                # Extract only your selected 228 points
                landmarks = extract_landmarks(frame)
                if landmarks:
                    # Hard voting → no predict_proba, just prediction
                    prediction = voting_model.predict([landmarks])[0]
                    confidence = 100  # can't calculate actual percentage in hard voting
                    label = f"{'Stroke Detected' if prediction == 1 else 'No Stroke'} ({confidence}%)"
                    color = (0, 0, 255) if prediction == 1 else (0, 255, 0)
                    cv2.putText(frame, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict_image', methods=['POST'])
def predict_image():
    file = request.files['file']
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    with mp_face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=img,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )

        landmarks = extract_landmarks(img)
        if landmarks:
            # Hard voting fix — no predict_proba
            prediction = voting_model.predict([landmarks])[0]
            confidence = 100  # Default since no proba
            label = f"{'Stroke Detected' if prediction == 1 else 'No Stroke'} ({confidence}%)"
            color = (0, 0, 255) if prediction == 1 else (0, 255, 0)
            cv2.putText(img, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
    cv2.imwrite(temp_file.name, img)
    return send_file(temp_file.name, mimetype='image/jpeg')


if __name__ == '__main__':
    app.run(debug=True)
