import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src import calibration_error
from paths import data_dir, results_dir, tables_dir
import argparse
import os
from datetime import datetime

print(f"Job started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Output aggregate performance tables.")
parser.add_argument("--data_type",   type=str, choices=["isotropic", "nonlinear"], required=True)
parser.add_argument("--n",           type=int,   default=500,  help="Training sample size")
parser.add_argument("--m",           type=float, default=0.3,  help="max_features for RF")
parser.add_argument("--target_rate", type=float, default=None,
                    help="Target event rate e.g. 0.2 or 0.5. Default None = unconstrained.")
parser.add_argument("--save",        action="store_true", help="Save tables to disk")
parser.add_argument("--alpha",       type=float, default=0.05,
                    help="Coverage level for ePIW (default 0.05 -> central 95%% interval).")
args = parser.parse_args()

tau      = args.target_rate if args.target_rate is not None else 0.5
rate_tag = f"_rate{args.target_rate}" if args.target_rate is not None else ""

TABLES_DIR = tables_dir(args.data_type)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
population = pd.read_csv(data_dir("DGP", args.data_type, f"population{rate_tag}.csv"))
true_risk  = population["p"].values
y_true     = population["Y"].values

def load_risk(path):
    try:
        return pd.read_csv(path).T   # transpose to (n_pop, B)
    except FileNotFoundError:
        print(f"WARNING: File not found, skipping -- {path}")
        return None

def load_model_set(tag):
    """Load all models for a given condition tag ('R' or 'F')."""
    return [
        (load_risk(results_dir(args.data_type, "Logistic",    f"n{args.n}", f"{tag}_risk_LBFGS{rate_tag}.csv")), "Log-LBFGS"),
        (load_risk(results_dir(args.data_type, "Logistic",    f"n{args.n}", f"{tag}_risk_SGD{rate_tag}.csv")),   "Log-SGD"),
        (load_risk(results_dir(args.data_type, "RandomForest", f"n{args.n}", f"{tag}_risk_mf{args.m}_mln10_ne500{rate_tag}.csv")),   "RF-S"),
        (load_risk(results_dir(args.data_type, "RandomForest", f"n{args.n}", f"{tag}_risk_mf{args.m}_mln1000_ne500{rate_tag}.csv")), "RF-L"),
        (load_risk(results_dir(args.data_type, "OneLayerNN",  f"n{args.n}", f"{tag}_risk_SGD_h7{rate_tag}.csv")),   "NN-S"),
        (load_risk(results_dir(args.data_type, "OneLayerNN",  f"n{args.n}", f"{tag}_risk_SGD_h100{rate_tag}.csv")), "NN-L"),
    ]

models_R = [(df, lbl) for df, lbl in load_model_set("R") if df is not None]
models_F = [(df, lbl) for df, lbl in load_model_set("F") if df is not None]

MODEL_LABELS = ["Log-LBFGS", "Log-SGD", "RF-S", "RF-L", "NN-S", "NN-L"]

print("Population rows:", len(population))
for df, label in models_R:
    print(f"R/{label}: {df.shape[0]} individuals, {df.shape[1]} replications")
for df, label in models_F:
    print(f"F/{label}: {df.shape[0]} individuals, {df.shape[1]} replications")

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def compute_epiw_individual(df, alpha=0.05):
    """ePIW per individual: width of central (1-alpha) prediction interval across B runs."""
    preds = df.values
    return np.quantile(preds, 1 - alpha / 2, axis=1) - np.quantile(preds, alpha / 2, axis=1)

def compute_edfr_individual(df, tau=0.5):
    """eDFR per individual: 2p(1-p) where p = fraction of runs classifying as positive."""
    p_pos = (df.values >= tau).astype(float).mean(axis=1)
    return 2 * p_pos * (1 - p_pos)

def compute_aggregate_perf(models):
    """Returns dict: label -> (ll_mean, ll_sd, auc_mean, auc_sd, cal_mean, cal_sd)."""
    out = {}
    for df, label in models:
        B   = df.shape[1]
        ll  = [_log_loss(y_true,          df.iloc[:, b].values) for b in range(B)]
        auc = [roc_auc_score(y_true,      df.iloc[:, b].values) for b in range(B)]
        cal = [calibration_error(y_true,  df.iloc[:, b].values) for b in range(B)]
        out[label] = (np.mean(ll), np.std(ll),
                      np.mean(auc), np.std(auc),
                      np.mean(cal), np.std(cal))
    return out

def compute_global_instability(models, alpha, tau, edfr_thresh=0.0):
    """Returns dict: label -> (mean_epiw, mean_edfr, n_affected)."""
    out = {}
    for df, label in models:
        epiw = compute_epiw_individual(df, alpha=alpha)
        edfr = compute_edfr_individual(df, tau=tau)
        out[label] = (epiw.mean(), edfr.mean(), int((edfr > edfr_thresh).sum()))
    return out

# ---------------------------------------------------------------------------
# Build and print plain-text table
# ---------------------------------------------------------------------------
def build_table(alpha, tau):
    agg   = compute_aggregate_perf(models_R)
    g_res = compute_global_instability(models_R, alpha, tau)
    g_fix = compute_global_instability(models_F, alpha, tau)

    loaded_R = {lbl for _, lbl in models_R}
    loaded_F = {lbl for _, lbl in models_F}
    labels   = [l for l in MODEL_LABELS if l in loaded_R and l in loaded_F]

    def _pm(a, b):  return f"{a:.3f} +/- {b:.3f}"
    def _fmt(x):    return f"{x:.3f}"

    sections = [
        ("Aggregate performance", [
            ("Log Loss",   [_pm(agg[l][0], agg[l][1]) for l in labels]),
            ("AUC",        [_pm(agg[l][2], agg[l][3]) for l in labels]),
            ("Cal. Error", [_pm(agg[l][4], agg[l][5]) for l in labels]),
        ]),
        ("Global instability: resampled training data", [
            ("mean ePIW",  [_fmt(g_res[l][0]) for l in labels]),
            ("mean eDFR",  [_fmt(g_res[l][1]) for l in labels]),
            ("N affected", [str(g_res[l][2])  for l in labels]),
        ]),
        ("Global instability: fixed training data", [
            ("mean ePIW",  [_fmt(g_fix[l][0]) for l in labels]),
            ("mean eDFR",  [_fmt(g_fix[l][1]) for l in labels]),
            ("N affected", [str(g_fix[l][2])  for l in labels]),
        ]),
    ]

    metric_w = max(len(r[0]) for _, rows in sections for r in rows) + 2
    col_w    = max(max(len(v) for v in r[1]) for _, rows in sections for r in rows)
    col_w    = max(col_w, max(len(l) for l in labels)) + 2
    total_w  = metric_w + col_w * len(labels)

    lines = []
    lines.append("=" * total_w)
    lines.append(f"{'':>{metric_w}}" + "".join(f"{l:>{col_w}}" for l in labels))
    lines.append("=" * total_w)
    for section_title, rows in sections:
        lines.append(f"  {section_title}")
        lines.append("-" * total_w)
        for metric, vals in rows:
            lines.append(f"  {metric:<{metric_w - 2}}" + "".join(f"{v:>{col_w}}" for v in vals))
        lines.append("=" * total_w)

    return "\n".join(lines)


def print_and_save_table(table_str):
    rate_str = f", rate={args.target_rate}" if args.target_rate is not None else ""
    print(f"\n{'#'*72}")
    print(f"  Combined Table  |  n={args.n}, {args.data_type}{rate_str}")
    print(f"{'#'*72}\n")
    print(table_str)
    print()

    if args.save:
        os.makedirs(TABLES_DIR, exist_ok=True)
        path = os.path.join(
            TABLES_DIR,
            f"{args.data_type}_combined_table_n{args.n}_tau{int(tau*100)}{rate_tag}.txt"
        )
        with open(path, "w") as f:
            f.write(table_str + "\n")
        print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
print_and_save_table(build_table(alpha=args.alpha, tau=tau))

print(f"\nJob completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)