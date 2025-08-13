import joblib
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
import numpy as np

# Load individual models
xgb = joblib.load('saved_models/xgb_model.pkl')
rf = joblib.load('saved_models/rf_model.pkl')
cat = joblib.load('saved_models/cat_model.pkl')

# Load dataset
def load_dataset():
    import os, cv2
    from src.utils.landmark_extractor import extract_landmarks
    stroke_dir = "C:\\Users\\ADMIN\\Downloads\\dataset\\main\\stroke_data"
    nostroke_dir = "C:\\Users\\ADMIN\\Downloads\\dataset\\main\\noStroke_data"
    X, y = [], []
    for label, folder in [(1, stroke_dir), (0, nostroke_dir)]:
        for fname in os.listdir(folder):
            path = os.path.join(folder, fname)
            img = cv2.imread(path)
            if img is not None:
                landmarks = extract_landmarks(img)
                if landmarks:
                    X.append(landmarks)
                    y.append(label)
    return np.array(X), np.array(y)

# Train the ensemble model
X, y = load_dataset()
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

voting_clf = VotingClassifier(
    estimators=[
        ('xgb', xgb),
        ('rf', rf),
        ('cat', cat)
    ],
    voting='hard'
)

voting_clf.fit(X_train, y_train)
joblib.dump(voting_clf, 'saved_models/voting_model.pkl')
print("Voting model trained and saved!")
