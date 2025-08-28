# Imports
import re
import os
import pandas as pd

# Define constants
DATA_PATH = "../data/training.csv"  # Update if needed
OUT_DIR   = "../output"
DATA_DIR  = "../data"
MODEL_DIR = "../models/baseline"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded dataset: {df.shape[0]:,} rows, {df.shape[1]:,} columns")
print(df.head(2))
print("Columns:", list(df.columns))

# ## Block 2 — Create binary labels, clean text, select identity columns

# 1) Binary label from continuous 'target'
df["label"] = (df["target"] >= 0.5).astype(int)

# 2) Minimal text cleaning function
def clean(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", " ", text)           # Remove URLs
    text = re.sub(r"@\w+", " ", text)                       # Remove @mentions
    text = re.sub(r"&amp;|&lt;|&gt;", " ", text)            # HTML entities
    text = re.sub(r"[^a-z0-9\s]", " ", text)                # Remove punctuation
    text = re.sub(r"\s+", " ", text).strip()                # Remove extra spaces
    return text.lower()

df = df.dropna(subset=["comment_text"])
df["comment_text"] = df["comment_text"].apply(clean)

# 3) Identity columns to retain
IDENTITY_CANDIDATES = [
    "male","female","transgender","other_gender",
    "black","white","asian","latino","other_race_or_ethnicity",
    "christian","jewish","muslim","hindu","buddhist","atheist","other_religion",
    "heterosexual","homosexual_gay_or_lesbian","bisexual","other_sexual_orientation",
    "physical_disability","intellectual_or_learning_disability","psychiatric_or_mental_illness",
    "other_disability"
]
identity_cols = [c for c in IDENTITY_CANDIDATES if c in df.columns]

# 4) Keep only needed columns
cols = ["comment_text", "label"] + identity_cols
df = df[cols]

print(f"✅ Cleaned dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
print(f"Identity columns found: {identity_cols}")
df.head(2)

# ## Block 3 — Train/Val split and save cleaned CSVs

from sklearn.model_selection import train_test_split

# Use stratified split so both train and val have similar label distribution
train_df, val_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)

# Save datasets
DATA_DIR = "../data"
os.makedirs(DATA_DIR, exist_ok=True)

df.to_csv(os.path.join(DATA_DIR, "preprocessed_jigsaw.csv"), index=False)
train_df.to_csv(os.path.join(DATA_DIR, "train_clean.csv"), index=False)
val_df.to_csv(os.path.join(DATA_DIR, "val_clean.csv"), index=False)

print(f"✅ Saved preprocessed dataset:")
print(f"  train: {len(train_df):,} rows")
print(f"  val:   {len(val_df):,} rows")
print(f"  identity columns: {identity_cols}")
