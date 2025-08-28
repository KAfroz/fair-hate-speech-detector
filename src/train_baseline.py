# ## Block 4 — Train DistilBERT Baseline

# Imports
from torch.utils.data import DataLoader, Dataset
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

DATA_DIR = "../data"

train_df = pd.read_csv(os.path.join(DATA_DIR, "train_clean.csv"))
val_df = pd.read_csv(os.path.join(DATA_DIR, "val_clean.csv"))

# Stratified sample so class balance is preserved
train_df = train_df.groupby("label", group_keys=False).apply(
    lambda x: x.sample(n=10000, random_state=42)).reset_index(drop=True)
val_df = val_df.groupby("label", group_keys=False).apply(
    lambda x: x.sample(n=2500, random_state=42)).reset_index(drop=True)

# Tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


class JigsawDataset(Dataset):
    def __init__(self, df, max_len=128):
        self.texts = df["comment_text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.enc = tokenizer(
            self.texts, truncation=True, padding=True, max_length=max_len
        )

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.enc["input_ids"][idx]),
            "attention_mask": torch.tensor(self.enc["attention_mask"][idx]),
            "labels": torch.tensor(self.labels[idx])
        }


train_ds = JigsawDataset(train_df)
val_ds = JigsawDataset(val_df)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

# Model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
).to(device)

# Optimizer & Scheduler
epochs = 3
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
num_training_steps = epochs * len(train_loader)
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=int(0.1 * num_training_steps), num_training_steps=num_training_steps
)


def evaluate(model, loader):
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            preds = torch.argmax(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }


for epoch in range(1, epochs+1):
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
    for batch in pbar:
        optimizer.zero_grad()
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=ids, attention_mask=mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    metrics = evaluate(model, val_loader)
    print(
        f"📊 Val: Acc={metrics['accuracy']:.3f}  P={metrics['precision']:.3f}  R={metrics['recall']:.3f}  F1={metrics['f1']:.3f}")

# Save model and tokenizer
MODEL_DIR = "../models/baseline"
os.makedirs(MODEL_DIR, exist_ok=True)
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
print(f"✅ Saved baseline model to {MODEL_DIR}")
