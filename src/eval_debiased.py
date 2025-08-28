# # ## Block 7 — Evaluate distilbert_debiased (MPS) with Fairness Metrics (filtered for tiny groups)

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# # -------------------
# # Config
# # -------------------
DATA_DIR = "../data"
MODEL_DIR = "../models/debiased"

# # Downsample validation per class for speed (set to None to use full val)
VAL_PER_CLASS = 2500   # try 1000–3000 on MPS for snappy runs

# # Fairness filtering thresholds
# need at least this many examples in each group (g==1 and g==0)
MIN_GROUP_N = 100
# and at least this many positives (y_true==1) in each group for EO
MIN_GROUP_POS = 20

BATCH_SIZE = 64
MAX_LEN = 128

# # -------------------
# # Load & (optionally) stratify val
# # -------------------
val_df = pd.read_csv(os.path.join(DATA_DIR, "val_clean.csv"))

# # keep identity columns (all non-text/label)
identity_cols = [c for c in val_df.columns if c not in [
    "comment_text", "label"]]

# optional stratified sample (no pandas deprecation warnings)
if VAL_PER_CLASS is not None:
    parts = []
    for k, g in val_df.groupby("label"):
        take = min(len(g), VAL_PER_CLASS)
        parts.append(g.sample(n=take, random_state=42))
    val_df = pd.concat(parts).sample(
        frac=1.0, random_state=42).reset_index(drop=True)

# print(f"Validation size: {len(val_df)} rows")

# -------------------
# Device
# -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------
# Tokenizer & Model
# -------------------
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_DIR).to(device)
model.eval()

# -------------------
# Dataset wrapper
# -------------------


class JigsawDataset(Dataset):
    def __init__(self, df, max_len=128):
        self.labels = df["label"].astype(int).to_numpy()
        self.enc = tokenizer(
            df["comment_text"].astype(str).tolist(),
            truncation=True,
            padding=True,
            max_length=max_len
        )

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.enc["input_ids"][idx]),
            "attention_mask": torch.tensor(self.enc["attention_mask"][idx]),
            "labels": torch.tensor(int(self.labels[idx])),
        }


val_ds = JigsawDataset(val_df, max_len=MAX_LEN)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# -------------------
# Predict
# -------------------
all_labels, all_preds = [], []
with torch.no_grad():
    for batch in val_loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        preds = torch.argmax(logits, dim=1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

y_true = np.array(all_labels)
y_pred = np.array(all_preds)

# Save debiased predictions
df_debiased = pd.DataFrame({"y_true": y_true, "y_pred_debiased": y_pred})
df_debiased.to_csv("../data/debiased_predictions.csv", index=False)


# -------------------
# Aggregate metrics
# -------------------
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, zero_division=0)
rec = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
# print(f"📊 Baseline Evaluation: Acc={acc:.3f}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")

# -------------------
# Fairness helpers
# -------------------


def dp_diff(y_pred, g):
    g = np.asarray(g).astype(int)
    if g.max() == g.min():
        return 0.0
    p1 = (y_pred[g == 1] == 1).mean() if (g == 1).sum() > 0 else 0.0
    p0 = (y_pred[g == 0] == 1).mean() if (g == 0).sum() > 0 else 0.0
    return abs(p1 - p0)


def eo_diff(y_true, y_pred, g):
    g = np.asarray(g).astype(int)

    def tpr(mask):
        gold_pos = (y_true == 1) & mask
        if gold_pos.sum() == 0:
            return 0.0
        return (y_pred[gold_pos] == 1).mean()
    return abs(tpr(g == 1) - tpr(g == 0))


def fpr_diff(y_true, y_pred, g):
    g = np.array(g).astype(int)

    def fpr(mask):
        negs = (y_true == 0) & mask
        if negs.sum() == 0:
            return 0.0
        return (y_pred[negs] == 1).mean()
    return abs(fpr(g == 1) - fpr(g == 0))


def safe_dp_eo(col, min_n=MIN_GROUP_N, min_pos=MIN_GROUP_POS):
    g = (val_df[col].fillna(0.0).to_numpy() >= 0.5).astype(int)
    n1, n0 = int((g == 1).sum()), int((g == 0).sum())
    y1_pos = int(((y_true == 1) & (g == 1)).sum())
    y0_pos = int(((y_true == 1) & (g == 0)).sum())
    ok = (n1 >= min_n) and (n0 >= min_n) and (
        y1_pos >= min_pos) and (y0_pos >= min_pos)
    if not ok:
        return None, None, (n1, n0, y1_pos, y0_pos)
    return dp_diff(y_pred, g), eo_diff(y_true, y_pred, g), (n1, n0, y1_pos, y0_pos)


# -------------------
# Any-identity fairness
# -------------------
any_identity = (val_df[identity_cols].fillna(
    0.0).to_numpy() >= 0.5).max(axis=1).astype(int)
# print("\nFairness (Any identity present vs none):")
# print(f"  DP diff = {dp_diff(y_pred, any_identity):.3f}")
# print(f"  EO diff = {eo_diff(y_true, y_pred, any_identity):.3f}")

# -------------------
# Per-identity fairness (unfiltered, then filtered)
# -------------------
# print("\nFairness per identity (UNFILTERED — may be noisy on tiny groups):")
for col in identity_cols:
    g = (val_df[col].fillna(0.0).to_numpy() >= 0.5).astype(int)
    if g.max() == g.min():
        continue
    # print(f"  {col:38s} {dp_diff(y_pred, g):.3f} / {eo_diff(y_true, y_pred, g):.3f}")

# print("\nFairness per identity (FILTERED — requires n1/n0 >= 100 and positives >= 20 in both):")
for col in identity_cols:
    g = (val_df[col].fillna(0.0).values >= 0.5).astype(int)
    n1, n0 = g.sum(), (1-g).sum()
    pos1 = ((y_true == 1) & (g == 1)).sum()
    pos0 = ((y_true == 1) & (g == 0)).sum()
    if min(n1, n0) < 100 or min(pos1, pos0) < 20:
        continue
    dp = dp_diff(y_pred, g)
    eo = eo_diff(y_true, y_pred, g)
    fpr = fpr_diff(y_true, y_pred, g)
    # print(f"  {col:35s} {dp:0.3f} / {eo:0.3f} / FPRΔ={fpr:0.3f}   (n1={n1}, n0={n0}, pos1={pos1}, pos0={pos0})")


# --- Compute group-specific thresholds to equalize positive rates (DP) ---
def predict_probs(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


probs = predict_probs(model, val_loader, device)

identity_cols = [c for c in val_df.columns if c not in [
    "comment_text", "label"]]
any_identity = (val_df[identity_cols].fillna(
    0.0).to_numpy() >= 0.5).max(axis=1).astype(int)


def group_thresholds_for_dp(probs, g, target_rate=None):
    if target_rate is None:
        # keep overall predicted positive rate
        target_rate = (probs >= 0.5).mean()

    def thr_for_group(p, r):
        q = np.clip(1.0 - r, 0.0, 1.0)
        return float(np.quantile(p, q)) if len(p) else 0.5
    t0 = thr_for_group(probs[g == 0], target_rate)
    t1 = thr_for_group(probs[g == 1], target_rate)
    return t0, t1


def dp_gap(y_hat, g):
    return abs((y_hat[g == 1] == 1).mean() - (y_hat[g == 0] == 1).mean())


# DP before
y_hat_default = (probs >= 0.5).astype(int)
dp_before = dp_gap(y_hat_default, any_identity)

# Find thresholds and apply
t0, t1 = group_thresholds_for_dp(probs, any_identity, target_rate=None)
y_hat_grouped = np.where(any_identity == 1, probs >=
                         t1, probs >= t0).astype(int)
dp_after = dp_gap(y_hat_grouped, any_identity)

# Report metrics trade-off


def report(y_true, y_pred, tag):
    print(f"{tag}: Acc={accuracy_score(y_true,y_pred):.3f} "
          f"P={precision_score(y_true,y_pred, zero_division=0):.3f} "
          f"R={recall_score(y_true,y_pred, zero_division=0):.3f} "
          f"F1={f1_score(y_true,y_pred, zero_division=0):.3f}")


# print("\n== Demographic Parity (any_identity) ==")
# print(f"DP gap before: {dp_before:.3f}")
# print(f"Thresholds -> t0={t0:.3f}, t1={t1:.3f}")
# print(f"DP gap after:  {dp_after:.3f}\n")
report(y_true, y_hat_default, "Default 0.5 threshold")
report(y_true, y_hat_grouped, "Grouped thresholds")

# compute f1-score per subgroups
for col in identity_cols:
    col_indices = val_df[val_df[col] == 1].index
    y_true_subgroup = y_true[col_indices]
    y_pred_subgroup = y_pred[col_indices]
    f1_subgroup = f1_score(y_true_subgroup, y_pred_subgroup, zero_division=0)
    print(f"F1-score for {col}: {f1_subgroup:.3f}")

# def f1score_per_identity(data):
#     import pandas as pd
#     from sklearn.metrics import f1_score

#     # Load your test dataset (with predictions included)
#     # df = pd.read_csv("../data/val_clean_with_ps.csv")

#     group_f1 = {}


#     for group in data["identity"].unique():
#         mask = data["identity"] == group
#         y_true_group = data.loc[mask, "y_true"]
#         y_pred_group = data.loc[mask, "y_pred"]

#         # compute F1 for this group
#         f1 = f1_score(y_true_group, y_pred_group, zero_division=0)
#         group_f1[group] = f1

#     print(group_f1)

# print("\n== F1-score (per identity) ==")
# f1score_per_identity(data_f1score)
