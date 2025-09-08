import cv2
import joblib
import mediapipe as mp
from src.utils.landmark_extractor import extract_landmarks

# Load trained voting model
voting_model = joblib.load('saved_models/voting_model.pkl')

# Mediapipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Define indices for selected facial regions (228 points)
# These include eyes, eyebrows, lips/smile, cheeks, jawline
# Source: MediaPipe FaceMesh landmark map
selected_indices = list(range(0, 10)) + list(range(61, 91)) + list(range(146, 178)) \
                 + list(range(181, 223))  # This covers key facial areas

cap = cv2.VideoCapture(0)
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            coords = []
            for idx, lm in enumerate(face_landmarks.landmark[:228]):
                if idx in selected_indices:
                    x, y = int(lm.x * w), int(lm.y * h)
                    coords.extend([lm.x, lm.y])
                    cv2.circle(display_frame, (x, y), 1, (0, 255, 255), -1)

            if coords:
                prediction = voting_model.predict([coords])[0]
                label = "Stroke Detected" if prediction == 1 else "No Stroke"
                color = (0, 0, 255) if prediction == 1 else (0, 255, 0)
                cv2.putText(display_frame, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Stroke Detection with FaceMesh", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
