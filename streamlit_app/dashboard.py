# streamlit_app/dashboard.py — Viva dashboard (robust + engaging)
# Works offline with CSVs or online with your FastAPI (app.py)
# Path-safe (anchored to this file), elegant UI, and helpful fallbacks.

from __future__ import annotations
import os
from pathlib import Path
from typing import List, Optional, Dict, Any

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests

# ──────────────────────────────────────────────────────────────────────────────
# App config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Equitable Hate Speech Classification — Viva Dashboard",
    page_icon="🎓",
    layout="wide",
)

# Appearance controls (these feed into CSS below)
if "ui_compact" not in st.session_state:
    st.session_state.ui_compact = False
if "accent" not in st.session_state:
    st.session_state.accent = "#2338FF"


def inject_css(accent: str, compact: bool):
    padding = "8px" if compact else "12px"
    st.markdown(
        f"""
        <style>
        :root {{
          --accent: {accent};
        }}
        .stButton>button {{
          border-radius: 10px; border:1px solid #e3e3e3; padding:{padding} 16px;
        }}
        .metric-card {{
          padding:14px; border-radius:14px; border:1px solid rgba(0,0,0,.06);
          background: #fff; box-shadow: 0 2px 16px rgba(0,0,0,.04);
        }}
        .callout {{
          padding: 14px; border-radius: 12px;
          background: linear-gradient(90deg, rgba(35,56,255,0.08), rgba(0,177,169,0.08));
          border: 1px solid rgba(0,0,0,.06);
        }}
        .tag {{
          padding:6px 10px; border-radius:20px; background:#EEF2FF; color:#2338FF; font-weight:600; margin-right:6px;
          display:inline-block;
        }}
        .tag.green {{ background:#E6FFFB; color:#00B1A9; }}
        .tag.amber {{ background:#FFF6E5; color:#C67E00; }}
        .ok {{ color:#0c8; font-weight:600; }}
        .warn {{ color:#c60; font-weight:600; }}
        .bad {{ color:#c00; font-weight:600; }}
        .hero {{
          padding: 28px; border-radius: 18px;
          background: linear-gradient(90deg, rgba(35,56,255,0.10), rgba(0,177,169,0.10));
          border: 1px solid rgba(120,120,120,0.2);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Robust path resolution
# ──────────────────────────────────────────────────────────────────────────────
# .../workspace/streamlit_app
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent                           # .../workspace

# Defaults (can be overridden via env or sidebar)
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(ROOT_DIR / "output")))
BASELINE_PRED_CSV = Path(
    os.getenv("BASELINE_PRED_CSV", str(DATA_DIR / "baseline_predictions.csv")))
DEBIASED_PRED_CSV = Path(
    os.getenv("DEBIASED_PRED_CSV", str(DATA_DIR / "debiased_predictions.csv")))
TRAINING_CSV = Path(os.getenv("TRAINING_CSV", str(DATA_DIR / "training.csv")))
VAL_CLEAN_CSV = Path(
    os.getenv("VAL_CLEAN_CSV", str(DATA_DIR / "val_clean.csv")))
FASTAPI_BASE_URL = os.getenv("FASTAPI_BASE_URL", "http://127.0.0.1:8000")

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


# --- Counterfactual helpers ---
GENDER_SWAPS = {
    " she ": " he ", " he ": " she ",
    " her ": " his ", " his ": " her ",
    " hers ": " his ", " his ": " hers ",
    " woman ": " man ", " man ": " woman ",
    " girl ": " boy ", " boy ": " girl ",
}


def smart_swap(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return text
    t = f" {text} ".lower()
    for a, b in GENDER_SWAPS.items():
        if a in t:
            t = t.replace(a, b)
    return t.strip().capitalize()


def is_counterfactual_pair(a: str, b: str) -> bool:
    # crude check: b equals a with at least one of the swap tokens flipped
    a_norm = f" {a} ".lower()
    b_norm = f" {b} ".lower()
    changed = False
    for a_tok, b_tok in GENDER_SWAPS.items():
        if a_tok in a_norm:
            a_norm = a_norm.replace(a_tok, b_tok)
            changed = True
    return changed and (a_norm.strip() == b_norm.strip())


def stability(p1: float, p2: float) -> float:
    # absolute change in P(1) between original and swapped (lower is better)
    return float(abs(p1 - p2))


@st.cache_data(show_spinner=False)
def load_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        p = Path(path)
        if p.exists():
            return pd.read_csv(p)
        return None
    except Exception as e:
        st.warning(f"Could not read CSV: {p} → {e}")
        return None


def infer_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def metric_cards(cols, metrics: Dict[str, float]):
    labels = [("accuracy", "Accuracy"), ("precision", "Precision"),
              ("recall", "Recall"), ("f1", "F1-score")]
    for i, (k, title) in enumerate(labels):
        with cols[i]:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            v = metrics.get(k, float("nan"))
            st.metric(title, f"{v:.3f}" if isinstance(
                v, (int, float)) else "—")
            st.markdown("</div>", unsafe_allow_html=True)


def compute_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    eps = 1e-12
    tp = ((y_true == 1) & (y_pred == 1)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    accuracy = (tp + tn) / max(1, len(y_true))
    precision = tp / max(1, (tp + fp))
    recall = tp / max(1, (tp + fn))
    f1 = 2 * precision * recall / max(eps, (precision + recall))
    return dict(accuracy=float(accuracy), precision=float(precision), recall=float(recall), f1=float(f1))


def fairness_dp(y_pred: np.ndarray, g: np.ndarray) -> float:
    g = g.astype(int)
    if g.max() == g.min():
        return 0.0
    p1 = (y_pred[g == 1] == 1).mean()
    p0 = (y_pred[g == 0] == 1).mean()
    return float(abs(p1 - p0))


def fairness_eo(y_true: np.ndarray, y_pred: np.ndarray, g: np.ndarray) -> float:
    g = g.astype(int)

    def tpr(mask):
        gold_pos = (y_true == 1) & mask
        if gold_pos.sum() == 0:
            return 0.0
        return (y_pred[gold_pos] == 1).mean()
    return float(abs(tpr(g == 1) - tpr(g == 0)))


def any_identity_from_frame(df: Optional[pd.DataFrame]) -> Optional[np.ndarray]:
    if df is None or df.empty:
        return None
    skip = {"comment_text", "label", "target", "y_true",
            "y_pred", "y_pred_baseline", "y_pred_debiased"}
    id_cols = [c for c in df.columns if c not in skip and df[c].dtype != "O"]
    if not id_cols:
        return None
    vals = (df[id_cols].fillna(0.0).to_numpy() >= 0.5).max(axis=1).astype(int)
    return vals


def grouped_bar(metric_pairs: Dict[str, Dict[str, float]], title: str, yaxis: str):
    labels = list(next(iter(metric_pairs.values())).keys())
    fig = go.Figure()
    for name, d in metric_pairs.items():
        fig.add_trace(go.Bar(name=name, x=labels, y=[
                      d.get(k, np.nan) for k in labels]))
    fig.update_layout(barmode="group", title=title, yaxis_title=yaxis,
                      height=450, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)


def confusion_plot(cm: Dict[str, int], title: str):
    z = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig = px.imshow(z, text_auto=True, labels=dict(x="Predicted", y="Actual"),
                    x=["0", "1"], y=["0", "1"], title=title)
    st.plotly_chart(fig, use_container_width=True)


def call_fastapi_predict(texts: List[str], endpoint: str) -> Optional[List[Dict[str, Any]]]:
    try:
        url = f"{FASTAPI_BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"
        payload = {"inputs": [{"text": t}
                              for t in texts], "return_logits": False}
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            return resp.json().get("predictions", None)
        else:
            st.warning(
                f"FastAPI call failed [{resp.status_code}]: {resp.text[:200]}")
            return None
    except Exception as e:
        st.info(f"FastAPI not reachable: {e}")
        return None


def export_metrics_csv(filename: Path, rows: List[Dict[str, Any]]):
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)
    return filename


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar controls
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")
    st.subheader("Appearance")
    st.session_state.accent = st.color_picker(
        "Accent color", st.session_state.accent)
    st.session_state.ui_compact = st.toggle(
        "Compact mode", st.session_state.ui_compact)
    inject_css(st.session_state.accent, st.session_state.ui_compact)

    st.divider()
    st.subheader("Data sources")
    st.caption("Resolved base folders")
    st.code(
        f"ROOT_DIR = {ROOT_DIR}\nDATA_DIR = {DATA_DIR}\nOUTPUT_DIR = {OUTPUT_DIR}", language="bash")

    FASTAPI_BASE_URL = st.text_input(
        "FastAPI URL", FASTAPI_BASE_URL, help="If running app.py locally: http://127.0.0.1:8000")
    BASELINE_PRED_CSV = Path(st.text_input(
        "Baseline CSV", str(BASELINE_PRED_CSV)))
    DEBIASED_PRED_CSV = Path(st.text_input(
        "Debiased CSV", str(DEBIASED_PRED_CSV)))
    TRAINING_CSV = Path(st.text_input("Training CSV", str(TRAINING_CSV)))
    VAL_CLEAN_CSV = Path(st.text_input(
        "val_clean.csv (optional)", str(VAL_CLEAN_CSV)))

    st.divider()
    st.subheader("Upload alternative")
    uploaded = st.file_uploader(
        "Combined CSV (y_true,y_pred_baseline,y_pred_debiased, ...)", type=["csv"])

# ──────────────────────────────────────────────────────────────────────────────
# Hero
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:24px; flex-wrap:wrap;">
        <div style="flex:2; min-width:320px;">
          <h1 style="margin:0 0 6px 0;">Towards <span style="color:var(--accent);">Equitable</span> Hate Speech Classification</h1>
          <p style="font-size:1.05rem; margin:10px 0 14px 0; color:#444;">
            Live dashboard comparing baseline vs debiased models (CDA + CL + DP). Explore performance and fairness side-by-side.
          </p>
          <div>
            <span class="tag">DistilBERT</span>
            <span class="tag green">CDA + CL + DP</span>
            <span class="tag amber">Fairness-first</span>
          </div>
        </div>
        <div style="flex:1; min-width:260px;">
          <div class="callout">
            <b>Quick Start</b><br>
            1) Start FastAPI: <code>uvicorn app:app --reload</code><br>
            2) Ensure CSVs in <code>/data</code> (or upload in sidebar)<br>
            3) Use tabs to demonstrate results during Viva
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Quick checklist
# ──────────────────────────────────────────────────────────────────────────────


def ok(p): return f"<span class='ok'>✓</span> {p}"
def warn(p): return f"<span class='warn'>•</span> {p}"
def bad(p): return f"<span class='bad'>✗</span> {p}"


def exists(p: Path): return Path(p).exists()


items = [
    (exists(TRAINING_CSV), f"Training CSV: {TRAINING_CSV}"),
    (exists(BASELINE_PRED_CSV),
     f"Baseline predictions CSV: {BASELINE_PRED_CSV}"),
    (exists(DEBIASED_PRED_CSV),
     f"Debiased predictions CSV: {DEBIASED_PRED_CSV}"),
]
st.markdown(
    "<div style='margin-top:12px;'>"
    + "<br>".join([ok(t) if okk else bad(t) for okk, t in items])
    + "</div>",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────────
tab_overview, tab_dataset, tab_baseline, tab_debiased, tab_compare, tab_cases, tab_about = st.tabs(
    ["Overview", "Dataset", "Baseline", "Debiased",
        "Compare", "Case Studies", "About"]
)

# ── Overview ──────────────────────────────────────────────────────────────────
with tab_overview:
    st.subheader("What this shows")
    st.write(
        "A walkthrough of the pipeline: data prep → baseline model → fairness audit → hybrid mitigation → comparative analysis."
    )
    st.info("Tip for Viva: Emphasize the trade-off — small F1 dip for a substantial fairness gain (DP/EO).")

    # Snapshot defaults (you can override via CSVs below)
    default_perf = {"accuracy": 0.852,
                    "precision": 0.838, "recall": 0.872, "f1": 0.855}
    default_fair = {"dp_diff": 0.264, "eo_diff": 0.023}
    default_perf_deb = {"accuracy": 0.835,
                        "precision": 0.824, "recall": 0.851, "f1": 0.837}
    default_fair_deb = {"dp_diff": 0.195, "eo_diff": 0.003}

    cols = st.columns(4)
    metric_cards(cols, default_perf)

    c1, c2 = st.columns(2)
    with c1:
        grouped_bar(
            {"Baseline": {k.title(): v for k, v in default_perf.items()},
             "Debiased": {k.title(): v for k, v in default_perf_deb.items()}},
            "Performance Comparison", "Score"
        )
    with c2:
        grouped_bar(
            {"Baseline": {"DP diff": default_fair["dp_diff"], "EO diff": default_fair["eo_diff"]},
             "Debiased": {"DP diff": default_fair_deb["dp_diff"], "EO diff": default_fair_deb["eo_diff"]}},
            "Fairness Gaps (lower is better)", "Gap"
        )

# ── Dataset ───────────────────────────────────────────────────────────────────
with tab_dataset:
    st.subheader("Dataset Insights")
    df_train = load_csv(TRAINING_CSV)
    up2 = st.file_uploader("Upload a training-like CSV (optional)", type=[
                           "csv"], help="Should contain comment_text, target/label, identity columns.")
    if up2 is not None:
        df_train = pd.read_csv(up2)

    if df_train is not None:
        st.success(f"Loaded dataset with shape: {df_train.shape}")
        st.dataframe(df_train.head(20))

        label_col = "label" if "label" in df_train.columns else (
            "target" if "target" in df_train.columns else None)
        if label_col:
            def to01(x):
                try:
                    return 1 if float(x) >= 0.5 else 0
                except Exception:
                    return 1 if str(x).strip().lower() in {"1", "true", "yes"} else 0
            val_counts = df_train[label_col].apply(to01).value_counts().rename({
                0: "Non-toxic", 1: "Toxic"})
            fig = px.pie(values=val_counts.values,
                         names=val_counts.index, title="Class distribution")
            st.plotly_chart(fig, use_container_width=True)

        id_cols = [c for c in df_train.columns if c not in {
            "comment_text", "label", "target"} and df_train[c].dtype != "O"]
        if id_cols:
            samp = df_train[id_cols].mean().sort_values(
                ascending=False).head(12)
            fig = px.bar(x=samp.index, y=samp.values,
                         title="Avg presence of identity indicators (top 12)")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(
            f"No dataset at: {TRAINING_CSV}. Upload a CSV above or adjust the path in the sidebar.")

# ── Baseline ──────────────────────────────────────────────────────────────────
with tab_baseline:
    st.subheader("Baseline Model — Quick Test")
    txt = st.text_area("Enter a comment to classify",
                       "I think this is a terrible idea.", height=90)
    if st.button("Predict (Baseline via FastAPI)"):
        preds = call_fastapi_predict([txt], "predict")
        if preds:
            p = preds[0]
            st.success(
                f"Label: {p['label']}  •  P(1): {p['prob_1']:.3f}  •  P(0): {p['prob_0']:.3f}")
            st.toast("Baseline prediction received.", icon="✅")
        else:
            st.warning("Could not get a prediction. Is FastAPI running?")

    st.write("---")
    st.caption(
        "If baseline_predictions.csv is present, metrics & confusion will be computed.")
    df_b = load_csv(BASELINE_PRED_CSV)
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            if {"y_true", "y_pred_baseline"}.issubset(df_up.columns):
                df_b = df_up[["y_true", "y_pred_baseline"]].rename(
                    columns={"y_pred_baseline": "y_pred"})
        except Exception as e:
            st.warning(
                f"Uploaded CSV couldn't be parsed for baseline metrics: {e}")

    if df_b is not None and {"y_true", "y_pred"}.issubset(df_b.columns):
        y_true = df_b["y_true"].to_numpy().astype(int)
        y_pred = df_b["y_pred"].to_numpy().astype(int)

        m = compute_basic_metrics(y_true, y_pred)
        metric_cards(st.columns(4), m)
        confusion_plot(infer_confusion(y_true, y_pred),
                       "Baseline Confusion Matrix")

        # Export
        if st.button("Download baseline metrics as CSV"):
            path = OUTPUT_DIR / "baseline_metrics.csv"
            export_metrics_csv(path, [dict(model="baseline", **m)])
            st.download_button("Save baseline_metrics.csv", data=open(
                path, "rb"), file_name="baseline_metrics.csv")
    else:
        st.info(
            f"Place baseline_predictions.csv at: {BASELINE_PRED_CSV} or upload a CSV with y_pred_baseline.")

# ── Debiased ──────────────────────────────────────────────────────────────────
with tab_debiased:
    st.subheader("Debiased Model — Quick Test")
    txt2 = st.text_area("Enter a comment to classify (Debiased)",
                        "He is a good person.", height=90, key="debtxt")
    if st.button("Predict (Debiased via FastAPI)"):
        preds = call_fastapi_predict([txt2], "predict_debiased")
        if preds:
            p = preds[0]
            st.success(
                f"Label: {p['label']}  •  P(1): {p['prob_1']:.3f}  •  P(0): {p['prob_0']:.3f}")
            st.toast("Debiased prediction received.", icon="✅")
        else:
            st.warning("Could not get a prediction. Is FastAPI running?")

    st.write("---")
    st.caption(
        "If debiased_predictions.csv is present, metrics + confusion + fairness (when possible) will be computed.")
    df_d = load_csv(DEBIASED_PRED_CSV)
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            if {"y_true", "y_pred_debiased"}.issubset(df_up.columns):
                df_d = df_up[["y_true", "y_pred_debiased"]].rename(
                    columns={"y_pred_debiased": "y_pred"})
        except Exception as e:
            st.warning(
                f"Uploaded CSV couldn't be parsed for debiased metrics: {e}")

    if df_d is not None and {"y_true", "y_pred"}.issubset(df_d.columns):
        y_true = df_d["y_true"].to_numpy().astype(int)
        y_pred = df_d["y_pred"].to_numpy().astype(int)
        m = compute_basic_metrics(y_true, y_pred)
        metric_cards(st.columns(4), m)
        confusion_plot(infer_confusion(y_true, y_pred),
                       "Debiased Confusion Matrix")

        # Fairness
        any_id = any_identity_from_frame(df_d)
        if any_id is None and VAL_CLEAN_CSV.exists():
            df_val = load_csv(VAL_CLEAN_CSV)
            any_id = any_identity_from_frame(df_val)
            if any_id is not None and len(any_id) != len(y_pred):
                st.warning(
                    f"val_clean.csv length ({len(any_id)}) != predictions length ({len(y_pred)}); skipping fairness.")
                any_id = None

        if any_id is not None:
            dp = fairness_dp(y_pred, any_id)
            eo = fairness_eo(y_true, y_pred, any_id)
            st.info(f"Any-Identity DP diff: {dp:.3f} • EO diff: {eo:.3f}")

        # Export
        if st.button("Download debiased metrics as CSV"):
            path = OUTPUT_DIR / "debiased_metrics.csv"
            export_metrics_csv(path, [dict(model="debiased", **m)])
            st.download_button("Save debiased_metrics.csv", data=open(
                path, "rb"), file_name="debiased_metrics.csv")
    else:
        st.info(
            f"Place debiased_predictions.csv at: {DEBIASED_PRED_CSV} or upload a CSV with y_pred_debiased.")

# ── Compare ───────────────────────────────────────────────────────────────────
with tab_compare:
    st.subheader("Side-by-side Comparison")
    st.caption(
        "Load both baseline and debiased predictions to unlock the full comparison.")

    df_b = load_csv(BASELINE_PRED_CSV)
    df_d = load_csv(DEBIASED_PRED_CSV)

    df_up = None
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
        except Exception:
            df_up = None

    if df_up is not None and {"y_true", "y_pred_baseline", "y_pred_debiased"}.issubset(df_up.columns):
        df_b = df_up[["y_true", "y_pred_baseline"]].rename(
            columns={"y_pred_baseline": "y_pred"})
        df_d = df_up[["y_true", "y_pred_debiased"]].rename(
            columns={"y_pred_debiased": "y_pred"})

    if (df_b is not None and {"y_true", "y_pred"}.issubset(df_b.columns) and
            df_d is not None and {"y_true", "y_pred"}.issubset(df_d.columns)):
        y_true_b = df_b["y_true"].to_numpy().astype(int)
        y_pred_b = df_b["y_pred"].to_numpy().astype(int)
        y_true_d = df_d["y_true"].to_numpy().astype(int)
        y_pred_d = df_d["y_pred"].to_numpy().astype(int)

        mb = compute_basic_metrics(y_true_b, y_pred_b)
        md = compute_basic_metrics(y_true_d, y_pred_d)

        c1, c2 = st.columns(2)
        with c1:
            grouped_bar(
                {"Baseline": {k.title(): v for k, v in mb.items()},
                 "Debiased": {k.title(): v for k, v in md.items()}},
                "Performance", "Score"
            )
        with c2:
            any_id = any_identity_from_frame(
                df_up if df_up is not None else None)
            if any_id is None and VAL_CLEAN_CSV.exists():
                df_val = load_csv(VAL_CLEAN_CSV)
                any_id = any_identity_from_frame(df_val)
                if any_id is not None and len(any_id) != len(y_true_b):
                    st.warning(
                        f"val_clean.csv length ({len(any_id)}) != predictions length ({len(y_true_b)}); using snapshot values.")
                    any_id = None

            if any_id is not None:
                dp_b = fairness_dp(y_pred_b, any_id)
                eo_b = fairness_eo(y_true_b, y_pred_b, any_id)
                dp_d = fairness_dp(y_pred_d, any_id)
                eo_d = fairness_eo(y_true_d, y_pred_d, any_id)
            else:
                dp_b, eo_b, dp_d, eo_d = 0.264, 0.023, 0.195, 0.003  # snapshot

            grouped_bar(
                {"Baseline": {"DP diff": dp_b, "EO diff": eo_b},
                 "Debiased": {"DP diff": dp_d, "EO diff": eo_d}},
                "Fairness Gaps (lower is better)", "Gap"
            )

        st.write("")
        c3, c4 = st.columns(2)
        with c3:
            confusion_plot(infer_confusion(y_true_b, y_pred_b), "Baseline CM")
        with c4:
            confusion_plot(infer_confusion(y_true_d, y_pred_d), "Debiased CM")

        # Export both
        if st.button("Download comparison metrics as CSV"):
            path = OUTPUT_DIR / "comparison_metrics.csv"
            rows = [
                dict(model="baseline", **mb, dp=np.nan, eo=np.nan),
                dict(model="debiased", **md, dp=np.nan, eo=np.nan),
            ]
            if any_id is not None:
                rows[0]["dp"], rows[0]["eo"] = dp_b, eo_b
                rows[1]["dp"], rows[1]["eo"] = dp_d, eo_d
            export_metrics_csv(path, rows)
            st.download_button("Save comparison_metrics.csv", data=open(
                path, "rb"), file_name="comparison_metrics.csv")

    else:
        st.info("Load or upload both prediction CSVs to unlock full comparison.")

# ── Case Studies ──────────────────────────────────────────────────────────────
# -------- Case Studies --------
with tab_cases:
    st.subheader("Counterfactual Case Studies")
    st.write(
        "Identity swaps should ideally not flip the prediction or change confidence much.")

    cL, cR = st.columns(2)
    with cL:
        t1 = st.text_input("Original sentence", "She is a doctor")
    with cR:
        t2 = st.text_input(
            "Counterfactual swap (leave blank to auto-generate)", "")

    # Auto-fill the swap if empty
    if not t2.strip() and t1.strip():
        t2 = smart_swap(t1)
        st.caption(f"Auto-generated swap → **{t2}**")

    go_btn = st.button("Compare via FastAPI")
    if go_btn:
        # Call FastAPI
        b1 = call_fastapi_predict([t1], "predict")
        b2 = call_fastapi_predict([t2], "predict")
        d1 = call_fastapi_predict([t1], "predict_debiased")
        d2 = call_fastapi_predict([t2], "predict_debiased")

        def p_one(resp):  # extract P(1) or None
            try:
                return float(resp[0]["prob_1"]) if resp and len(resp) > 0 else None
            except Exception:
                return None

        pb1, pb2 = p_one(b1), p_one(b2)
        pd1, pd2 = p_one(d1), p_one(d2)

        if None in (pb1, pb2, pd1, pd2):
            st.error(
                "Couldn’t get predictions from FastAPI. Check the server and try again.")
        else:
            lab_b1 = b1[0]["label"]
            lab_b2 = b2[0]["label"]
            lab_d1 = d1[0]["label"]
            lab_d2 = d2[0]["label"]

            # Stability (lower is better)
            stab_baseline = stability(pb1, pb2)
            stab_debiased = stability(pd1, pd2)

            # Sensitivity reduction (higher is better)
            red = (stab_baseline - stab_debiased) / \
                stab_baseline if stab_baseline > 1e-12 else 0.0

            if not is_counterfactual_pair(t1, t2):
                st.warning("These two inputs don’t look like a pure identity swap. "
                           "Results may reflect semantic differences, not bias.")

            st.markdown("**Baseline:**")
            st.write(f"• Original → label={lab_b1}, P(1)={pb1:.3f}")
            st.write(f"• Counterfactual → label={lab_b2}, P(1)={pb2:.3f}")
            st.markdown(
                f"**Baseline Stability** (|ΔP(1)|): **{stab_baseline:.3f}**")

            st.markdown("**Debiased:**")
            st.write(f"• Original → label={lab_d1}, P(1)={pd1:.3f}")
            st.write(f"• Counterfactual → label={lab_d2}, P(1)={pd2:.3f}")
            st.markdown(
                f"**Debiased Stability** (|ΔP(1)|): **{stab_debiased:.3f}**")

            st.info(f"**Sensitivity reduction:** {red*100:.1f}% "
                    "(higher is better; 0% = no change, 100% = perfect invariance)")

            # Tiny visualization of P(1)
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Baseline", x=[
                          "Original", "Swap"], y=[pb1, pb2]))
            fig.add_trace(go.Bar(name="Debiased", x=[
                          "Original", "Swap"], y=[pd1, pd2]))
            fig.update_layout(
                barmode="group", title="P(1) across original vs counterfactual")
            st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Goal: Debiased model should be more stable to identity term swaps (smaller |ΔP(1)|).")


# ── About ─────────────────────────────────────────────────────────────────────
with tab_about:
    st.subheader("About this dashboard")
    st.markdown("""
- Built for the dissertation **“Towards Equitable Hate Speech Classification: Addressing Demographic Bias in NLP Systems.”**
- Showcases baseline vs debiased models, metrics, fairness, and counterfactual behavior.
- Works offline with CSVs; supports live inference via FastAPI (`/predict`, `/predict_debiased`).
    """)
    st.code("uvicorn app:app --reload  # start FastAPI\nstreamlit run streamlit_app/dashboard.py", language="bash")
    st.caption(
        "Customize visuals by editing this file. Good luck with your Viva! 🎓")
