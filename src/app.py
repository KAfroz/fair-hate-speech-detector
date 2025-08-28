import os
import torch
import uvicorn
import numpy as np
from typing import List, Optional, Literal, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field, validator

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
)

# ----------------------------
# Config
# ----------------------------
BASELINE_MODEL_DIR = os.getenv("MODEL_DIR", "../models/baseline")
DEBIASED_MODEL_DIR = os.getenv("DEBIASED_MODEL_DIR", "../models/debiased")
MAX_LEN = int(os.getenv("MAX_LEN", "128"))

# Prefer Apple MPS (Metal) if available, else CUDA, else CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# ----------------------------
# Pydantic request/response models
# ----------------------------


class PredictItem(BaseModel):
    text: str = Field(..., description="Input text to classify")


class PredictRequest(BaseModel):
    inputs: List[PredictItem]
    return_logits: bool = False

    @validator("inputs")
    @classmethod
    def non_empty(cls, v):
        if not v:
            raise ValueError("`inputs` must contain at least one item.")
        return v


class Prediction(BaseModel):
    label: Literal[0, 1]
    prob_1: float
    prob_0: float
    logits: Optional[List[float]] = None


class PredictResponse(BaseModel):
    predictions: List[Prediction]
    meta: Dict[str, Any]

# ----------------------------
# FastAPI app with lifespan (startup/shutdown)
# ----------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load tokenizer + both models once at startup.
    Clean up on shutdown.
    """
    global tokenizer, model_baseline, model_debiased

    # Tokenizer — load from baseline dir (both models share vocab)
    tokenizer = DistilBertTokenizerFast.from_pretrained(BASELINE_MODEL_DIR)

    # Baseline model
    model_baseline = DistilBertForSequenceClassification.from_pretrained(
        BASELINE_MODEL_DIR)
    model_baseline.eval().to(DEVICE)

    # Debiased model
    model_debiased = DistilBertForSequenceClassification.from_pretrained(
        DEBIASED_MODEL_DIR)
    model_debiased.eval().to(DEVICE)

    yield  # ---- application runs here ----

    # Cleanup (mostly relevant when using CUDA)
    del tokenizer
    del model_baseline
    del model_debiased
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

app = FastAPI(
    title="DistilBERT Classification API",
    version="1.0.0",
    description="Binary sequence classifier (baseline & debiased) served via FastAPI.",
    lifespan=lifespan,
)

# ----------------------------
# Utility
# ----------------------------


@torch.inference_mode()
def _predict_with_model(
    texts: List[str],
    model: DistilBertForSequenceClassification,
    return_logits: bool = False
) -> List[Prediction]:
    """
    Runs tokenization + model forward + softmax and returns structured predictions.
    """
    enc = tokenizer(
        [t if isinstance(t, str) else str(t) for t in texts],
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}

    logits = model(**enc).logits            # [B, 2]
    probs = torch.softmax(logits, dim=-1)  # class-0, class-1

    probs_np = probs.detach().cpu().numpy()
    logits_np = logits.detach().cpu().numpy()

    out: List[Prediction] = []
    for i in range(probs_np.shape[0]):
        p0, p1 = float(probs_np[i, 0]), float(probs_np[i, 1])
        label = int(np.argmax(probs_np[i]))
        item = {
            "label": label,
            "prob_1": round(p1, 6),
            "prob_0": round(p0, 6),
        }
        if return_logits:
            item["logits"] = [float(x) for x in logits_np[i].tolist()]
        out.append(Prediction(**item))
    return out

# ----------------------------
# Health
# ----------------------------


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "baseline_dir": BASELINE_MODEL_DIR,
        "debiased_dir": DEBIASED_MODEL_DIR,
        "max_len": MAX_LEN,
    }

# ----------------------------
# Predict — baseline
# ----------------------------


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    preds = _predict_with_model(
        texts=[x.text for x in req.inputs],
        model=model_baseline,
        return_logits=req.return_logits,
    )
    return PredictResponse(
        predictions=preds,
        meta={
            "count": len(preds),
            "device": str(DEVICE),
            "model_dir": BASELINE_MODEL_DIR,
            "type": "baseline",
            "max_len": MAX_LEN,
        },
    )

# ----------------------------
# Predict — debiased
# ----------------------------


@app.post("/predict_debiased", response_model=PredictResponse)
def predict_debiased(req: PredictRequest):
    preds = _predict_with_model(
        texts=[x.text for x in req.inputs],
        model=model_debiased,
        return_logits=req.return_logits,
    )
    return PredictResponse(
        predictions=preds,
        meta={
            "count": len(preds),
            "device": str(DEVICE),
            "model_dir": DEBIASED_MODEL_DIR,
            "type": "debiased",
            "max_len": MAX_LEN,
        },
    )


# ----------------------------
# Entrypoint
# ----------------------------
if __name__ == "__main__":
    # `reload=True` is handy during local dev; turn off in prod/docker
    uvicorn.run("server:app", host="0.0.0.0", port=int(
        os.getenv("PORT", "8000")), reload=False)
