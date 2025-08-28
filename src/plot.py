# make_comparison_plots.py
# Generates comparison charts for baseline vs debiased models
# Charts: (1) Performance metrics, (2) Fairness metrics
# Optional: confusion matrix plotting helper (call it if you have values)

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# -----------------------------
# 1) Hard-coded metrics (from your results)
# -----------------------------
metrics = {
    "baseline": {
        "accuracy": 0.852,
        "precision": 0.838,
        "recall": 0.872,
        "f1": 0.855,
        "dp_diff": 0.264,
        "eo_diff": 0.023,
    },
    "debiased": {
        "accuracy": 0.835,
        "precision": 0.824,
        "recall": 0.851,
        "f1": 0.837,
        "dp_diff": 0.195,
        "eo_diff": 0.003,
    }
}

# Where to save figures
OUT_DIR = os.path.abspath("../output")
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# 2) Helper: add value labels on bars
# -----------------------------
def add_bar_labels(ax, rects, fmt="{:.3f}"):
    for r in rects:
        height = r.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(r.get_x() + r.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=9
        )

# -----------------------------
# 3) Performance comparison (grouped bar chart)
# -----------------------------
def plot_performance_comparison(m):
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    baseline_vals = [m["baseline"]["accuracy"], m["baseline"]["precision"], m["baseline"]["recall"], m["baseline"]["f1"]]
    debiased_vals = [m["debiased"]["accuracy"], m["debiased"]["precision"], m["debiased"]["recall"], m["debiased"]["f1"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, baseline_vals, width, label="Baseline")
    rects2 = ax.bar(x + width/2, debiased_vals, width, label="Debiased")

    ax.set_ylabel("Score")
    ax.set_title("Performance Comparison: Baseline vs Debiased")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend()

    add_bar_labels(ax, rects1)
    add_bar_labels(ax, rects2)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "performance_comparison.png")
    fig.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")
    plt.show()


# -----------------------------
# 4) Fairness comparison (grouped bar chart)
# -----------------------------
def plot_fairness_comparison(m):
    labels = ["DP diff (↓ better)", "EO diff (↓ better)"]
    baseline_vals = [m["baseline"]["dp_diff"], m["baseline"]["eo_diff"]]
    debiased_vals = [m["debiased"]["dp_diff"], m["debiased"]["eo_diff"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, baseline_vals, width, label="Baseline")
    rects2 = ax.bar(x + width/2, debiased_vals, width, label="Debiased")

    ax.set_ylabel("Gap")
    ax.set_title("Fairness Comparison: Baseline vs Debiased")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.legend()

    add_bar_labels(ax, rects1)
    add_bar_labels(ax, rects2)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "fairness_comparison.png")
    fig.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")
    plt.show()


# -----------------------------
# 5) (Optional) Confusion Matrix plotting helper
#    Call this if/when you have cm arrays:
#    e.g., plot_confusion_matrix(np.array([[TN, FP],[FN, TP]]), title="Baseline CM")
# -----------------------------
def plot_confusion_matrix_from_csv(csv_file, y_true_col, y_pred_col, title, out_name):
    # Load CSV
    df = pd.read_csv(csv_file)
    
    # Extract y_true and y_pred
    y_true = df[y_true_col]
    y_pred = df[y_pred_col]
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Pred 0", "Pred 1"], 
                yticklabels=["True 0", "True 1"])
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    
    # Save
    plt.savefig(out_name, dpi=300)
    plt.show()
    print(f"Confusion matrix saved to {out_name}")

def stats_distribution():
    # Load dataset (update path accordingly)
    df = pd.read_csv("../data/training.csv")

    # Columns that represent identity subgroups
    identity_columns = [
       "male","female","transgender","other_gender",
        "black","white","asian","latino","other_race_or_ethnicity",
        "christian","jewish","muslim","hindu","buddhist","atheist","other_religion",
        "heterosexual","homosexual_gay_or_lesbian","bisexual","other_sexual_orientation",
        "physical_disability","intellectual_or_learning_disability","psychiatric_or_mental_illness",
        "other_disability"
    ]

    # --- Dataset statistics ---
    total_samples = len(df)
    toxic_samples = (df["target"] >= 0.5).sum()
    non_toxic_samples = (df["target"] < 0.5).sum()

    print(f"Total samples: {total_samples}")
    print(f"Toxic samples: {toxic_samples} ({toxic_samples/total_samples:.2%})")
    print(f"Non-toxic samples: {non_toxic_samples} ({non_toxic_samples/total_samples:.2%})")

    # Identity group stats
    identity_stats = df[identity_columns].sum().sort_values(ascending=False)
    print("\nIdentity subgroup counts:\n", identity_stats)

    # --- Plot distribution ---
    plt.figure(figsize=(10,6))
    identity_stats.plot(kind="bar")
    plt.title("Distribution of Identity Subgroups in Jigsaw Dataset")
    plt.ylabel("Number of Comments")
    plt.xlabel("Identity Subgroup")
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "stats_distribution.png")
    plt.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")
    plt.show()

    # Toxic vs Non-toxic per subgroup
    toxicity_by_group = {}
    for col in identity_columns:
        group_df = df[df[col] >= 0.5]
        if len(group_df) > 0:
            toxic_ratio = (group_df["target"] >= 0.5).mean()
            toxicity_by_group[col] = toxic_ratio
            print(f"{col}: {toxic_ratio:.2%}")

    plt.figure(figsize=(10,6))
    pd.Series(toxicity_by_group).sort_values().plot(kind="barh", color="orange")
    plt.title("Toxicity Ratio per Identity Subgroup")
    plt.xlabel("Proportion of Toxic Comments")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "toxicity_ratio_per_identity_subgroup.png")
    plt.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")
    plt.show()





# -----------------------------
# 6) Run
# -----------------------------
if __name__ == "__main__":
    # plot_performance_comparison(metrics)
    # plot_fairness_comparison(metrics)

    # Example usage:
    # plot_confusion_matrix_from_csv("../data/baseline_predictions.csv", "y_true", "y_pred_baseline",
                            #    "Baseline Confusion Matrix", "../output/cm_baseline.png")

    # plot_confusion_matrix_from_csv("../data/debiased_predictions.csv", "y_true", "y_pred_debiased",
                            #    "Debiased Confusion Matrix", "../output/cm_debiased.png")
    
    stats_distribution()

    # Example (uncomment and provide real values if available):
    # baseline_cm = np.array([[TN_b, FP_b], [FN_b, TP_b]])
    # debiased_cm = np.array([[TN_d, FP_d], [FN_d, TP_d]])
    # plot_confusion_matrix(baseline_cm, title="Baseline Confusion Matrix", out_name="cm_baseline.png")
    # plot_confusion_matrix(debiased_cm, title="Debiased Confusion Matrix", out_name="cm_debiased.png")
