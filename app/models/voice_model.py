import os
import numpy as np
import librosa
import torch
import torch.nn as nn

MODEL_PATH = "ml_training/saved_models/voice_model/voice_model.pth"
SAMPLE_RATE = 16000
N_MFCC = 40
MAX_AUDIO_LEN = 5
TARGET_TIME = 300

class VoiceLSTM(nn.Module):
    def __init__(self, input_size=N_MFCC, hidden_size=64,
                 num_layers=2, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, batch_first=True
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

_model = None

def load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Voice model not found at {MODEL_PATH}")
        _model = VoiceLSTM()
        _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        _model.eval()
    return _model

def extract_features(audio_path):
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    y, _ = librosa.effects.trim(y, top_db=20)
    max_len = SAMPLE_RATE * MAX_AUDIO_LEN
    if len(y) > max_len:
        y = y[:max_len]
    else:
        y = np.pad(y, (0, max_len - len(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    feat = mfcc.T
    if feat.shape[0] >= TARGET_TIME:
        feat = feat[:TARGET_TIME]
    else:
        pad = np.zeros((TARGET_TIME - feat.shape[0], feat.shape[1]))
        feat = np.vstack([feat, pad])
    return feat

def predict_voice(audio_path):
    model = load_model()
    feat = extract_features(audio_path)
    x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        score = float(probs[0][1].item())
    return score