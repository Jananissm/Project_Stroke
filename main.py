import cv2
import joblib
from src.utils.landmark_extractor import extract_landmarks

voting_model = joblib.load('saved_models/voting_model.pkl')

cap = cv2.VideoCapture(0)
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()
    landmarks = extract_landmarks(frame)

    if landmarks:
        prediction = voting_model.predict([landmarks])[0]
        label = "Stroke Detected" if prediction == 1 else "No Stroke"
        color = (0, 0, 255) if prediction == 1 else (0, 255, 0)
        cv2.putText(display_frame, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Stroke Detection", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
