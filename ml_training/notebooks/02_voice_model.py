import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import json

# ============================================================
# CONFIG
# ============================================================
SAMPLE_RATE = 16000
N_MFCC = 40
MAX_AUDIO_LEN = 5  # seconds
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-3
OUTPUT_DIR = "ml_training/saved_models/voice_model"
DATA_PATH = "ml_training/datasets/processed/voice_dataset.csv"

# ============================================================
# FEATURE EXTRACTION
# ============================================================
def extract_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        y, _ = librosa.effects.trim(y, top_db=20)

        max_len = SAMPLE_RATE * MAX_AUDIO_LEN
        if len(y) > max_len:
            y = y[:max_len]
        else:
            y = np.pad(y, (0, max_len - len(y)))

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        return mfcc.T  # shape: (time_steps, n_mfcc)
    except Exception as e:
        print(f"[WARN] Could not process {audio_path}: {e}")
        return None

# ============================================================
# DATASET CLASS
# ============================================================
class VoiceDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

# ============================================================
# MODEL
# ============================================================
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
        out = self.fc(out)
        return out

# ============================================================
# METRICS
# ============================================================
def compute_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }

# ============================================================
# DUMMY DATA (agar CSV nahi hai)
# ============================================================
def create_dummy_data():
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    dummy_audio_dir = "ml_training/datasets/processed/dummy_audio"
    os.makedirs(dummy_audio_dir, exist_ok=True)

    rows = []
    for i in range(10):
        audio_path = os.path.join(dummy_audio_dir, f"sample_{i}.wav")
        if not os.path.exists(audio_path):
            sr = SAMPLE_RATE
            duration = 2
            t = np.linspace(0, duration, sr * duration)
            freq = 200 + (i * 30)
            y = np.sin(2 * np.pi * freq * t).astype(np.float32)
            sf.write(audio_path, y, sr)

        label = i % 2
        rows.append({"audio_path": audio_path, "label": label})

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PATH, index=False)
    return df

# ============================================================
# TRAIN
# ============================================================
def train():
    print("=" * 60)
    print("VOICE MODEL TRAINING (Librosa + LSTM)")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"[WARN] {DATA_PATH} not found. Creating dummy data...")
        df = create_dummy_data()
    else:
        df = pd.read_csv(DATA_PATH)

    print(f"Total samples: {len(df)}")

    features, labels = [], []
    for _, row in df.iterrows():
        feat = extract_features(row["audio_path"])
        if feat is not None:
            features.append(feat)
            labels.append(row["label"])

    print(f"Features extracted: {len(features)}")

    if len(features) < 2:
        print("❌ Not enough valid features to train. Exiting.")
        return

    # Pad/truncate to same time length
    target_time = 300  # ~3 seconds @ 16kHz with hop=512
    padded = []
    for f in features:
        if f.shape[0] >= target_time:
            padded.append(f[:target_time])
        else:
            pad = np.zeros((target_time - f.shape[0], f.shape[1]))
            padded.append(np.vstack([f, pad]))

    X = np.array(padded)
    y = np.array(labels)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_ds = VoiceDataset(X_train, y_train)
    val_ds = VoiceDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VoiceLSTM().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0
    metrics = {}

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                outputs = model(xb)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(yb.numpy())

        metrics = compute_metrics(all_labels, all_preds)
        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Loss: {total_loss/len(train_loader):.4f} | "
            f"Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}"
        )

        if metrics["accuracy"] > best_val_acc:
            best_val_acc = metrics["accuracy"]
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            torch.save(
                model.state_dict(),
                os.path.join(OUTPUT_DIR, "voice_model.pth")
            )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅ Voice model saved to {OUTPUT_DIR}")
    return metrics

if __name__ == "__main__":
    train()