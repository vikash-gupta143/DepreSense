import os
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from torch.utils.data import Dataset
import json

# ============================================================
# CONFIG
# ============================================================
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
OUTPUT_DIR = "ml_training/saved_models/text_model"
DATA_PATH = "ml_training/datasets/processed/text_dataset.csv"

# ============================================================
# DATASET CLASS
# ============================================================
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ============================================================
# METRICS
# ============================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

# ============================================================
# LOAD DATA
# ============================================================
def load_data(path):
    """
    CSV format expected:
    text,label
    "I feel very sad...",1
    "I am happy today...",0
    """
    if not os.path.exists(path):
        print(f"[WARN] {path} not found. Creating dummy data for testing...")
        dummy = pd.DataFrame({
            "text": [
                "I feel hopeless and sad all the time",
                "I enjoy my life and feel happy",
                "Nothing makes me happy anymore",
                "I am excited about my future",
                "I feel worthless and tired",
                "I had a great day with friends",
                "I can't sleep and feel empty",
                "I am grateful for my life",
                "I feel like a failure",
                "I am looking forward to tomorrow"
            ],
            "label": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        })
        os.makedirs(os.path.dirname(path), exist_ok=True)
        dummy.to_csv(path, index=False)
        return dummy

    return pd.read_csv(path)

# ============================================================
# TRAIN
# ============================================================
def train():
    print("=" * 60)
    print("TEXT MODEL TRAINING (DistilBERT)")
    print("=" * 60)

    df = load_data(DATA_PATH)
    print(f"Total samples: {len(df)}")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df["text"].tolist(),
        df["label"].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, MAX_LEN)
    val_dataset = TextDataset(val_texts, val_labels, tokenizer, MAX_LEN)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        logging_steps=10,
        save_total_limit=2,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer
    )

    print("\nStarting training...")
    trainer.train()

    print("\nEvaluating...")
    results = trainer.evaluate()
    print("Evaluation results:", results)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Model saved to {OUTPUT_DIR}")
    return results

if __name__ == "__main__":
    train()