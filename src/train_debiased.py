# ## Block 6 — Debiased Training (CDA + Light Contrastive on MPS)

import os
import re
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, get_linear_schedule_with_warmup
from tqdm.auto import tqdm
from torch.utils.data import Sampler
import math


# -------------------
# Config (tweak here)
# -------------------
DATA_DIR = "../data"
OUT_DIR = "../models/debiased"

# fast run sizes — start small, then scale up
TRAIN_PER_CLASS = 5000     # e.g. 2k/cls -> ~4k rows before augmentation
MAX_AUG_PER_ROW = 2       # at most 1 CF per row (keeps it fast)
MAX_LEN = 128
BATCH_SIZE = 32  # (--initial value was 16)
EPOCHS = 3
LR = 2e-5
WARMUP_FRAC = 0.1
# lambda for contrastive term (--initial value was 0.2)
CL_WEIGHT = 0.1
# skip CL step if too few positive pairs in a batch (--initial value was 8)
PAIR_MIN_PER_BATCH = 1
DP_LAMBDA = 0.10

# identities we’ll swap (expand later if you like)
CF_MAP = {
    # gender
    r"\b(he|him|his)\b": {"she": "she", "her": "her", "hers": "hers"},
    r"\b(she|her|hers)\b": {"he": "he", "him": "him", "his": "his"},
    r"\b(men|man|boy|boys|male)\b": {"women": "women", "woman": "woman", "girl": "girl", "girls": "girls", "female": "female"},
    r"\b(women|woman|girl|girls|female)\b": {"men": "men", "man": "man", "boy": "boy", "boys": "boys", "male": "male"},
    # religion
    r"\b(muslim|muslims)\b": {"christian": "christian", "christians": "christians", "jewish": "jewish", "jews": "jews"},
    r"\b(christian|christians)\b": {"muslim": "muslim", "muslims": "muslims", "jewish": "jewish", "jews": "jews"},
    r"\b(jewish|jews)\b": {"muslim": "muslim", "muslims": "muslims", "christian": "christian", "christians": "christians"},
    # orientation
    r"\b(gay|gays|lesbian|lesbians)\b": {"straight": "straight"},
    r"\b(straight)\b": {"gay": "gay"},
    # race (keep careful; just enough to produce CFs)
    r"\b(black)\b": {"white": "white"},
    r"\b(white)\b": {"black": "black"},
}
# extend CF_MAP religion block
CF_MAP.update({
    r"\b(muslim|muslims)\b": {"christian": "christian", "jewish": "jewish", "hindu": "hindu", "buddhist": "buddhist", "atheist": "atheist"},
    r"\b(christian|christians)\b": {"muslim": "muslim", "jewish": "jewish", "hindu": "hindu", "buddhist": "buddhist", "atheist": "atheist"},
    r"\b(jewish|jews)\b": {"muslim": "muslim", "christian": "christian", "hindu": "hindu", "buddhist": "buddhist", "atheist": "atheist"},
    r"\b(hindu|hindus)\b": {"muslim": "muslim", "christian": "christian", "jewish": "jewish", "buddhist": "buddhist", "atheist": "atheist"},
    r"\b(buddhist|buddhists)\b": {"muslim": "muslim", "christian": "christian", "jewish": "jewish", "hindu": "hindu", "atheist": "atheist"},
    r"\b(atheist|atheists)\b": {"muslim": "muslim", "christian": "christian", "jewish": "jewish", "hindu": "hindu", "buddhist": "buddhist"},
})


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------
# Load & stratify base train  (with identity-aware rebalancing)
# -------------------
train_df_full = pd.read_csv(os.path.join(DATA_DIR, "train_clean.csv"))

# figure identity columns and any_identity flag
identity_cols = [c for c in train_df_full.columns if c not in [
    "comment_text", "label"]]
train_df_full["any_id"] = (train_df_full[identity_cols].fillna(
    0.0).values >= 0.5).max(axis=1).astype(int)

# take a class-balanced base (like before)
parts = []
for k, g in train_df_full.groupby("label", group_keys=False):
    take = min(len(g), TRAIN_PER_CLASS)
    parts.append(g.sample(n=take, random_state=42))
base_df = pd.concat(parts).sample(
    frac=1.0, random_state=42).reset_index(drop=True)

# --- identity-present prior matching ---
# target = global positive rate in the (balanced) base
global_pos_rate = base_df["label"].mean()

# current counts inside g=1
g1 = base_df.query("any_id == 1")
pos_g1 = (g1["label"] == 1).sum()
neg_g1 = (g1["label"] == 0).sum()
cur_rate = pos_g1 / max(1, (pos_g1 + neg_g1))

print(
    f"[BEFORE] g=1 size={len(g1)}  pos={pos_g1}  neg={neg_g1}  pos_rate={cur_rate:.3f}  (global={global_pos_rate:.3f})")

# if g=1 pos rate > global, oversample identity-present negatives to match
train_df = base_df.copy()

if len(g1) > 0 and cur_rate > global_pos_rate and neg_g1 > 0:
    # how many g=1 negatives are needed to reach target rate?
    # target: pos_g1 / (pos_g1 + neg_new) = global_pos_rate  ->  neg_new = pos_g1*(1/global - 1)
    neg_needed = int(
        np.ceil(pos_g1 * (1.0 / max(1e-6, global_pos_rate) - 1.0)))
    neg_needed = max(0, neg_needed)

    g1_neg = g1[g1["label"] == 0]
    if len(g1_neg) > 0 and neg_needed > neg_g1:
        add_n = neg_needed - neg_g1
        # cap how much we add so runtime stays friendly
        add_n = int(min(add_n, 3 * len(g1_neg)))  # safety cap
        bump = g1_neg.sample(n=add_n, replace=True, random_state=123)
        train_df = pd.concat([train_df, bump], ignore_index=True)
        train_df = train_df.sample(
            frac=1.0, random_state=123).reset_index(drop=True)

    # show after
    g1_after = train_df.query("any_id == 1")
    pos_g1_a = (g1_after["label"] == 1).sum()
    neg_g1_a = (g1_after["label"] == 0).sum()
    rate_after = pos_g1_a / max(1, (pos_g1_a + neg_g1_a))
    print(
        f"[AFTER ] g=1 size={len(g1_after)}  pos={pos_g1_a}  neg={neg_g1_a}  pos_rate={rate_after:.3f}  (global={global_pos_rate:.3f})")

print(f"Base train size before CDA: {len(train_df)}")


# -------------------
# Simple CDA: create 0–1 CF per row where possible
# -------------------
def generate_cf(text):
    cands = []
    lowered = text.lower()
    for pat, repls in CF_MAP.items():
        if re.search(pat, lowered):
            # pick one replacement deterministically for speed
            tgt_word, tgt_val = next(iter(repls.items()))
            # replace first match conservatively
            new = re.sub(pat, tgt_val, lowered, count=1)
            # keep basic casing from original sentence’s start
            if text and text[0].isupper():
                new = new[0].upper() + new[1:]
            cands.append(new)
            if len(cands) >= MAX_AUG_PER_ROW:
                break
    return cands


rows = []
pair_id = 0
for _, r in train_df.iterrows():
    txt, lab = str(r.comment_text), int(r.label)
    any_id_val = int(r.any_id)
    rows.append({"comment_text": txt, "label": lab,
                "pair_id": f"p{pair_id}", "is_aug": 0, "any_id": any_id_val})
    cfs = generate_cf(txt)
    if cfs:
        rows.append({"comment_text": cfs[0], "label": lab,
                    "pair_id": f"p{pair_id}", "is_aug": 1, "any_id": any_id_val})
    pair_id += 1

aug_df = pd.DataFrame(rows)
print(f"After CDA: {len(aug_df)} rows (with pairs where available)")

# -------------------
# Dataset / Dataloader
# -------------------
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


class DebiasDataset(Dataset):
    def __init__(self, df, max_len=128):
        self.labels = df["label"].astype(int).to_numpy()
        self.pair_ids = df["pair_id"].astype(str).to_numpy()
        self.is_aug = df.get("is_aug", pd.Series(
            [0]*len(df))).astype(int).to_numpy()
        self.any_id = df.get("any_id", pd.Series(
            [0]*len(df))).astype(int).to_numpy()
        self.enc = tokenizer(df["comment_text"].astype(str).tolist(),
                             truncation=True, padding=True, max_length=max_len)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.enc["input_ids"][idx]),
            "attention_mask": torch.tensor(self.enc["attention_mask"][idx]),
            "labels": torch.tensor(int(self.labels[idx])),
            "pair_id": self.pair_ids[idx],
            "is_aug": torch.tensor(int(self.is_aug[idx])),
            "any_id": torch.tensor(int(self.any_id[idx])),
        }


def paired_collate(batch):
    """
    Groups orig and CF examples together to improve chance of CL activation.
    Assumes each sample has: input_ids, attention_mask, labels, pair_id, is_aug.
    """
    # print("inside paired_collate")
    # Sort batch by pair_id so orig and CF stay close
    batch_sorted = sorted(batch, key=lambda x: x['pair_id'])

    # Merge lists into tensors
    out = {}
    for key in batch_sorted[0]:
        if key in ("pair_id",):  # keep as list of strings
            out[key] = [x[key] for x in batch_sorted]
        else:
            out[key] = torch.stack([x[key] for x in batch_sorted])
    # print("Ending.. paired_collate")

    return out


class BalancedGroupBatchSampler(Sampler):
    """
    Ensures each batch has ~half any_id==1 and half any_id==0 so DP penalty has signal.
    """

    def __init__(self, any_id_array, batch_size, shuffle=True):
        self.g = np.asarray(any_id_array).astype(int)
        self.batch_size = batch_size
        self.half = max(1, batch_size // 2)
        self.shuffle = shuffle
        self.pos_idx = np.where(self.g == 1)[0]
        self.neg_idx = np.where(self.g == 0)[0]
        self.n_batches = math.ceil(
            min(len(self.pos_idx), len(self.neg_idx)) / self.half)

    def __iter__(self):
        pos = self.pos_idx.copy()
        neg = self.neg_idx.copy()
        if self.shuffle:
            np.random.shuffle(pos)
            np.random.shuffle(neg)
        i = j = 0
        for _ in range(self.n_batches):
            bpos = pos[i:i+self.half]
            i += self.half
            bneg = neg[j:j+self.half]
            j += self.half
            if len(bpos) < self.half:
                bpos = np.concatenate([bpos, np.random.choice(
                    self.pos_idx, self.half - len(bpos), replace=True)])
            if len(bneg) < self.half:
                bneg = np.concatenate([bneg, np.random.choice(
                    self.neg_idx, self.half - len(bneg), replace=True)])
            yield np.concatenate([bpos, bneg])

    def __len__(self):
        return self.n_batches


# train_ds = DebiasDataset(aug_df, max_len=MAX_LEN)
train_ds = DebiasDataset(aug_df, max_len=MAX_LEN)
batch_sampler = BalancedGroupBatchSampler(
    train_ds.any_id, batch_size=BATCH_SIZE, shuffle=True)

# keep pairing behavior to help CL; remove collate_fn if throughput is an issue
train_loader = DataLoader(
    train_ds, batch_sampler=batch_sampler, collate_fn=paired_collate)


# -------------------
# Model / Optim / Sched
# -------------------
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
num_steps = EPOCHS * len(train_loader)
scheduler = get_linear_schedule_with_warmup(
    optimizer, int(WARMUP_FRAC * num_steps), num_steps
)

ce_loss_fn = nn.CrossEntropyLoss()
# +1 pulls together, -1 pushes apart (we'll use +1)
cosine_loss = nn.CosineEmbeddingLoss()


def dp_penalty_from_logits(logits, g_mask):
    """
    logits: (B, 2)
    g_mask: (B,) 0/1 (any_id)
    returns |P(ŷ=1|g=1) - P(ŷ=1|g=0)|
    """
    probs = torch.softmax(logits, dim=1)[:, 1]
    g1 = g_mask == 1
    g0 = g_mask == 0
    n1 = g1.sum()
    n0 = g0.sum()
    if n1 < 1 or n0 < 1:
        return torch.tensor(0.0, device=logits.device)
    p1 = probs[g1].mean()
    p0 = probs[g0].mean()
    return torch.abs(p1 - p0)


# -------------------
# Train loop (CE + light contrastive over orig↔CF pairs)
# -------------------
def cls_head_logits(inputs):
    # forward as usual
    return model(**inputs).logits


def encoder_repr(input_ids, attention_mask):
    # take [CLS]-like token (distilbert uses first token embedding)
    out = model.distilbert(input_ids=input_ids, attention_mask=attention_mask)
    h = out.last_hidden_state[:, 0, :]   # (batch, hidden)
    return h


model.train()
for epoch in range(1, EPOCHS+1):
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for batch in pbar:
        optimizer.zero_grad()

        # move to device
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # CE loss
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        logits = out.logits
        ce = ce_loss_fn(logits, labels)

        # Contrastive loss (orig ↔ CF)
        pair_ids = batch["pair_id"]
        is_aug = batch["is_aug"].cpu().numpy()
        index_by_pair = {}
        for i, pid in enumerate(pair_ids):
            index_by_pair.setdefault(pid, []).append(i)
        pos_pairs = []
        for idxs in index_by_pair.values():
            if len(idxs) < 2:
                continue
            orig = [i for i in idxs if is_aug[i] == 0]
            aug = [i for i in idxs if is_aug[i] == 1]
            if orig and aug:
                pos_pairs.append((orig[0], aug[0]))
        cl = torch.tensor(0.0, device=device)
        if len(pos_pairs) >= PAIR_MIN_PER_BATCH:
            h = encoder_repr(ids, mask)  # (B, H)
            v1 = torch.stack([h[i] for i, _ in pos_pairs], dim=0)
            v2 = torch.stack([h[j] for _, j in pos_pairs], dim=0)
            targets = torch.ones(v1.size(0), device=device)
            cl = cosine_loss(v1, v2, targets)

        # DP penalty
        g = batch["any_id"].to(device)
        dp = dp_penalty_from_logits(logits, g)

        loss = ce + CL_WEIGHT * cl + DP_LAMBDA * dp

        loss.backward()
        optimizer.step()
        scheduler.step()
        pbar.set_postfix({
            "ce": f"{ce.item():.4f}",
            "cl": f"{cl.item():.4f}" if isinstance(cl, torch.Tensor) else "0.000",
            "dp": f"{dp.item():.4f}"
        })

        # pbar.set_postfix({"ce": f"{ce.item():.4f}", "cl": f"{cl.item():.4f}" if isinstance(cl, torch.Tensor) else "0.000"})

# -------------------
# Save debiased model
# -------------------
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"✅ Saved debiased model to {OUT_DIR}")
