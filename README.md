# Viva Dashboard — Equitable Hate Speech Classification

This is a Streamlit dashboard to present your dissertation work live in a Viva.

## Folder structure

```
project-root/
├─ models/
│  ├─ baseline/          # (optional) HF model for baseline
│  └─ debiased/          # (optional) HF model for debiased
├─ data/
│  ├─ training.csv       # (optional) for dataset stats
│  ├─ val_clean.csv      # (optional) used for any-identity fairness calc
│  ├─ baseline_predictions.csv   # (optional) y_true,y_pred
│  └─ debiased_predictions.csv   # (optional) y_true,y_pred
├─ output/
│  └─ (optional) saved plots
├─ app.py                # FastAPI (optional, for live inference)
└─ streamlit_app/
   └─ dashboard.py
```

## Quickstart

```bash
# 1) Create venv and install
pip install -r requirements.txt

# 2) (Optional) start FastAPI for live inference in another terminal
uvicorn app:app --reload

# 3) Launch Streamlit
streamlit run streamlit_app/dashboard.py
```

You can run fully offline by providing CSVs (baseline/debiased predictions).
For fairness gaps on "any-identity", having `data/val_clean.csv` helps.
