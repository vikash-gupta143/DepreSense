import os
import numpy as np
import cv2
import mediapipe as mp
import torch
import torch.nn as nn

MODEL_PATH = "ml_training/saved_models/face_model/face_model.pth"

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    min_detection_confidence=0.5
)

class FaceMLP(nn.Module):
    def __init__(self, input_size=1404, hidden_size=256, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)

_model = None

def load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Face model not found at {MODEL_PATH}")
        _model = FaceMLP()
        _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        _model.eval()
    return _model

def extract_landmarks(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None
    landmarks = results.multi_face_landmarks[0].landmark
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()

def predict_face(image_path):
    model = load_model()
    feat = extract_landmarks(image_path)
    if feat is None:
        return 0.5  # neutral if no face detected
    x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        score = float(probs[0][1].item())
    return score