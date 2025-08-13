import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

# Selected landmark indices (MediaPipe FaceMesh reference)
# Covering eyes, eyebrows, lips/smile, cheeks, jawline
# These are chosen from the full 468-point model but limited to the first 228 range
selected_indices = (
    list(range(0, 10)) +        # jawline front
    list(range(61, 91)) +       # lips and smile
    list(range(146, 178)) +     # eyebrows and cheeks
    list(range(181, 223))       # eyes and surroundings
)

def extract_landmarks(image):
    """
    Extracts selected 2D facial landmarks (only 228 key points related to
    eyes, eyebrows, smile/lips, cheeks, jawline) from an image.
    Returns a flat list [x1, y1, x2, y2, ...] or None if no face detected.
    """
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True
    ) as face_mesh:

        results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            coords = []
            for idx, lm in enumerate(landmarks.landmark[:228]):
                if idx in selected_indices:
                    coords.extend([lm.x, lm.y])
            return coords
    return None
