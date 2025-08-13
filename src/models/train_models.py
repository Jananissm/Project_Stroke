import os
import cv2
import joblib
import numpy as np
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from src.utils.landmark_extractor import extract_landmarks
from sklearn.preprocessing import StandardScaler




def load_dataset(folder_stroke, folder_nostroke):
    X, y = [], []
    for label, folder in [(1, folder_stroke), (0, folder_nostroke)]:
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            img = cv2.imread(fpath)
            if img is not None:
                landmarks = extract_landmarks(img)
                if landmarks:
                    X.append(landmarks)
                    y.append(label)
    return np.array(X), np.array(y)


def train_and_save_models():
    stroke_path = 'C:\\Users\\ADMIN\\Downloads\\dataset\\main\\stroke_data'
    no_stroke_path = 'C:\\Users\\ADMIN\\Downloads\\dataset\\main\\noStroke_data'

    print("Loading dataset...")
    X, y = load_dataset(stroke_path, no_stroke_path)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training XGBoost...")
    xgb = XGBClassifier()
    xgb.fit(X_train, y_train)
    joblib.dump(xgb, 'saved_models/xgb_model.pkl')

    print("Training Random Forest...")
    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    joblib.dump(rf, 'saved_models/rf_model.pkl')

    print("Training CatBoost...")
    cat = CatBoostClassifier(verbose=0)
    cat.fit(X_train, y_train)
    joblib.dump(cat, 'saved_models/cat_model.pkl')

    print("Models saved successfully!")


if __name__ == "__main__":
    train_and_save_models()
