import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src import calibration_error
from paths import BASE, data_dir, results_dir, tables_dir
import argparse
import os
from datetime import datetime

print(f"Job started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Output aggregate performance tables for GUSTO-I.")
parser.add_argument("--m",     type=float, default=0.3, help="max_features for RF")
parser.add_argument("--save",  action="store_true",     help="Save tables to disk")
parser.add_argument("--alpha", type=float, default=0.05,
                    help="Coverage level for ePIW (default 0.05 -> central 95%% interval).")
args = parser.parse_args()

TAU        = 0.07
TABLES_DIR = tables_dir("gusto")

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
test_pred = pd.read_csv(data_dir("gusto", "gusto_test_predictions.csv"))
y_true    = test_pred["day30"].values.astype(float)
n_test    = len(y_true)
print(f"Test set rows: {n_test}")

def load_risk(path):
    try:
        return pd.read_csv(path).T   # transpose to (n_test, B)
    except FileNotFoundError:
        print(f"WARNING: File not found, skipping -- {path}")
        return None

def load_model_set(tag):
    return [
        (load_risk(results_dir("gusto", "Logistic",     f"{tag}_risk_sklearn.csv")),                        "Log-LBFGS"),
        (load_risk(results_dir("gusto", "RandomForest", f"{tag}_risk_mf{args.m}_mln10_ne500.csv")),         "RF-S"),
        (load_risk(results_dir("gusto", "RandomForest", f"{tag}_risk_mf{args.m}_mln1000_ne500.csv")),       "RF-L"),
        (load_risk(results_dir("gusto", "OneLayerNN",   f"{tag}_wd0.001_risk_Adam_h7.csv")),                "NN1L-S"),
        (load_risk(results_dir("gusto", "OneLayerNN",   f"{tag}_wd0.001_risk_Adam_h500.csv")),              "NN1L-L"),
        (load_risk(results_dir("gusto", "TwoLayerNN",   f"{tag}_wd0.001_risk_Adam_h7_h27.csv")),            "NN2L-S"),
        (load_risk(results_dir("gusto", "TwoLayerNN",   f"{tag}_wd0.001_risk_Adam_h500_h2500.csv")),        "NN2L-L"),
    ]

models_F = [(df, lbl) for df, lbl in load_model_set("F") if df is not None and df.shape[0] == n_test]

MODEL_LABELS = ["Log-LBFGS", "RF-S", "RF-L", "NN1L-S", "NN1L-L", "NN2L-S", "NN2L-L"]

for df, label in models_F:
    print(f"F/{label}: {df.shape[0]} individuals, {df.shape[1]} replications")

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def _auc(y, p):
    return roc_auc_score(y, p)

def _cal_error(y, p):
    return calibration_error(y, p)

def compute_epiw_individual(df, alpha=0.05):
    """ePIW per individual: width of central (1-alpha) prediction interval across B runs."""
    preds = df.values
    lower = np.quantile(preds, alpha / 2,     axis=1)
    upper = np.quantile(preds, 1 - alpha / 2, axis=1)
    return upper - lower

def compute_edfr_individual(df, tau=TAU):
    """eDFR per individual: 2p(1-p) where p = fraction of runs classifying as positive."""
    preds = df.values
    p_pos = (preds >= tau).astype(float).mean(axis=1)
    return 2 * p_pos * (1 - p_pos)

# ---------------------------------------------------------------------------
# Compute metrics
# ---------------------------------------------------------------------------
def fmt(x):
    return f"{x:.3f}"

def compute_aggregate_perf(models):
    """Returns dict: label -> (ll_mean, ll_sd, auc_mean, auc_sd, cal_mean, cal_sd)."""
    out = {}
    for df, label in models:
        B   = df.shape[1]
        ll  = [_log_loss(y_true,  df.iloc[:, b].values) for b in range(B)]
        auc = [_auc(y_true,       df.iloc[:, b].values) for b in range(B)]
        cal = [_cal_error(y_true, df.iloc[:, b].values) for b in range(B)]
        out[label] = (
            np.mean(ll),  np.std(ll),
            np.mean(auc), np.std(auc),
            np.mean(cal), np.std(cal),
        )
    return out

def compute_global_instability(models, alpha, tau, edfr_thresh=0.0):
    """Returns dict: label -> (mean_epiw, mean_edfr, n_affected) over full test set."""
    out = {}
    for df, label in models:
        epiw       = compute_epiw_individual(df, alpha=alpha)
        edfr       = compute_edfr_individual(df, tau=tau)
        n_affected = int((edfr > edfr_thresh).sum())
        out[label] = (epiw.mean(), edfr.mean(), n_affected)
    return out

# ---------------------------------------------------------------------------
# Build and print plain-text table
# ---------------------------------------------------------------------------
def build_table(alpha, tau):
    agg   = compute_aggregate_perf(models_F)
    g_fix = compute_global_instability(models_F, alpha, tau)

    labels = [l for l in MODEL_LABELS if l in {lbl for _, lbl in models_F}]

    if not labels:
        raise RuntimeError("No models loaded -- check file paths.")

    sections = [
        ("Aggregate performance", [
            ("Log Loss",   [f"{agg[l][0]:.3f} +/- {agg[l][1]:.3f}" for l in labels]),
            ("AUC",        [f"{agg[l][2]:.3f} +/- {agg[l][3]:.3f}" for l in labels]),
            ("Cal. Error", [f"{agg[l][4]:.3f} +/- {agg[l][5]:.3f}" for l in labels]),
        ]),
        ("Global instability: fixed training data", [
            ("mean ePIW",  [fmt(g_fix[l][0]) for l in labels]),
            ("mean eDFR",  [fmt(g_fix[l][1]) for l in labels]),
            ("N affected", [str(g_fix[l][2]) for l in labels]),
        ]),
    ]

    # Column widths
    metric_w = max(len(r[0]) for _, rows in sections for r in rows) + 2
    col_w    = max(max(len(v) for v in r[1]) for _, rows in sections for r in rows)
    col_w    = max(col_w, max(len(l) for l in labels)) + 2
    total_w  = metric_w + col_w * len(labels)

    lines = []
    header = f"{'':>{metric_w}}" + "".join(f"{l:>{col_w}}" for l in labels)
    lines.append("=" * total_w)
    lines.append(header)
    lines.append("=" * total_w)

    for section_title, rows in sections:
        lines.append(f"  {section_title}")
        lines.append("-" * total_w)
        for metric, vals in rows:
            lines.append(f"  {metric:<{metric_w - 2}}" + "".join(f"{v:>{col_w}}" for v in vals))
        lines.append("=" * total_w)

    return "\n".join(lines)


def print_and_save_table(table_str):
    print(f"\n{'#'*72}")
    print(f"  Combined Table  |  GUSTO-I  |  tau={TAU}")
    print(f"{'#'*72}\n")
    print(table_str)
    print()

    if args.save:
        os.makedirs(TABLES_DIR, exist_ok=True)
        path = os.path.join(TABLES_DIR, f"gusto_combined_table_tau{int(TAU*100)}.txt")
        with open(path, "w") as f:
            f.write(table_str + "\n")
        print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
table_str = build_table(alpha=args.alpha, tau=TAU)
print_and_save_table(table_str)

print(f"\nJob completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)