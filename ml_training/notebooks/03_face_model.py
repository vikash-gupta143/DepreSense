import os
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import json

# ============================================================
# CONFIG
# ============================================================
IMG_SIZE = 64
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-3
OUTPUT_DIR = "ml_training/saved_models/face_model"
DATA_PATH = "ml_training/datasets/processed/face_dataset.csv"

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    min_detection_confidence=0.5
)

# ============================================================
# FEATURE EXTRACTION (facial landmarks)
# ============================================================
def extract_landmarks(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None
        landmarks = results.multi_face_landmarks[0].landmark
        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
        return coords.flatten()  # 468 * 3 = 1404 features
    except Exception as e:
        print(f"[WARN] Could not process {image_path}: {e}")
        return None

# ============================================================
# DATASET CLASS
# ============================================================
class FaceDataset(Dataset):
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
    dummy_img_dir = "ml_training/datasets/processed/dummy_faces"
    os.makedirs(dummy_img_dir, exist_ok=True)

    rows = []
    for i in range(10):
        img_path = os.path.join(dummy_img_dir, f"face_{i}.jpg")
        if not os.path.exists(img_path):
            # Generate a simple synthetic face-like image with colored circles
            img = np.zeros((256, 256, 3), dtype=np.uint8)
            cv2.circle(img, (128, 128), 80, (200, 180, 160), -1)
            cv2.circle(img, (100, 100), 10, (0, 0, 0), -1)
            cv2.circle(img, (156, 100), 10, (0, 0, 0), -1)
            cv2.ellipse(img, (128, 170), (40, 20), 0, 0, 180, (0, 0, 200), 2)
            cv2.imwrite(img_path, img)

        label = i % 2
        rows.append({"image_path": img_path, "label": label})

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PATH, index=False)
    return df

# ============================================================
# TRAIN
# ============================================================
def train():
    print("=" * 60)
    print("FACE MODEL TRAINING (MediaPipe + MLP)")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"[WARN] {DATA_PATH} not found. Creating dummy data...")
        df = create_dummy_data()
    else:
        df = pd.read_csv(DATA_PATH)

    print(f"Total samples: {len(df)}")

    features, labels = [], []
    for _, row in df.iterrows():
        feat = extract_landmarks(row["image_path"])
        if feat is not None:
            features.append(feat)
            labels.append(row["label"])

    print(f"Features extracted: {len(features)}")

    if len(features) < 2:
        print("❌ Not enough valid features to train. Exiting.")
        return

    X = np.array(features)
    y = np.array(labels)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_ds = FaceDataset(X_train, y_train)
    val_ds = FaceDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FaceMLP().to(device)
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
                os.path.join(OUTPUT_DIR, "face_model.pth")
            )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅ Face model saved to {OUTPUT_DIR}")
    return metrics

if __name__ == "__main__":
    train()