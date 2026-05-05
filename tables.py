import sys
sys.path.insert(0, '/sfs/gpfs/tardis/home/zrc3hc/diagnostics/')
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src import calibration_error
import argparse
import os
from datetime import datetime

print(f"Job started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Output aggregate performance tables.")
parser.add_argument("--data_type",   type=str, choices=["isotropic", "nonlinear"], required=True)
parser.add_argument("--n",           type=int, default=500,  help="Training sample size")
parser.add_argument("--condition",   choices=["Resampled", "Fixed", "Both"], default="Resampled")
parser.add_argument("--m",           type=float, default=0.3, help="max_features for RF")
parser.add_argument("--target_rate", type=float, default=None,
                    help="Target event rate e.g. 0.2 or 0.5. Default None = unconstrained.")
parser.add_argument("--save",        action="store_true", help="Save tables to disk")
parser.add_argument("--alpha",       type=float, default=0.05,
                    help="Coverage level for ePIW (default 0.05 → central 95%% interval).")
parser.add_argument("--bin_width",   type=float, default=0.1,
                    help="Risk bin width for binned instability table (default 0.1).")
parser.add_argument("--bin_on",      choices=["true", "mean_pred"], default="true",
                    help="Bin individuals by true risk ('true') or mean predicted risk ('mean_pred').")
args = parser.parse_args()

# tau mirrors target_rate; fall back to 0.5 when target_rate is not set
tau = args.target_rate

if args.condition == "Resampled":
    tag   = "R"
    title = "Resampled Training Data"
elif args.condition == "Fixed":
    tag   = "F"
    title = "Fixed Training Data"
elif args.condition == "Both":
    tag   = "B"
    title = "Resampled & Varying Seed"
else:
    raise NotImplementedError(f"Condition '{args.condition}' not supported.")

# File tag for target_rate — mirrors run_experiment.py convention
rate_tag     = f"_rate{args.target_rate}" if args.target_rate is not None else ""
pop_rate_tag = rate_tag

BASE       = "/sfs/gpfs/tardis/home/zrc3hc/diagnostics"
TABLES_DIR = f"{BASE}/tables/{args.data_type}"

def load_risk(path):
    try:
        return pd.read_csv(path).T   # transpose to (n_pop, B)
    except FileNotFoundError:
        print(f"WARNING: File not found, skipping — {path}")
        return None

def _rf_path(mln):
    return (
        f"{BASE}/results/{args.data_type}/RandomForest/n{args.n}/"
        f"{tag}_risk_mf{args.m}_mln{mln}_ne500{rate_tag}.csv"
    )

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
population    = pd.read_csv(
    f"{BASE}/data/DGP/{args.data_type}/population{pop_rate_tag}.csv"
)

logistic_LBFGS       = load_risk(f"{BASE}/results/{args.data_type}/Logistic/n{args.n}/{tag}_risk_LBFGS{rate_tag}.csv")
logistic_SGD         = load_risk(f"{BASE}/results/{args.data_type}/Logistic/n{args.n}/{tag}_risk_SGD{rate_tag}.csv")
random_forest_small  = load_risk(_rf_path(10))
random_forest_medium = load_risk(_rf_path(100))
random_forest_large  = load_risk(_rf_path(1000))
NN_1L_small          = load_risk(f"{BASE}/results/{args.data_type}/OneLayerNN/n{args.n}/{tag}_risk_SGD_h7{rate_tag}.csv")
NN_1L_medium         = load_risk(f"{BASE}/results/{args.data_type}/OneLayerNN/n{args.n}/{tag}_risk_SGD_h40{rate_tag}.csv")
NN_1L_large          = load_risk(f"{BASE}/results/{args.data_type}/OneLayerNN/n{args.n}/{tag}_risk_SGD_h100{rate_tag}.csv")

true_risk = population["p"].values
y_true    = population["Y"].values

models = [
    (logistic_LBFGS,       "Log-LBFGS"),
    (logistic_SGD,         "Log-SGD"),
    (random_forest_small,  "RF-S"),
    (random_forest_medium, "RF-M"),
    (random_forest_large,  "RF-L"),
    (NN_1L_small,          "NN-S"),
    (NN_1L_medium,         "NN-M"),
    (NN_1L_large,          "NN-L"),
]

models = [(df, label) for df, label in models if df is not None]

print("Population rows:", len(population))
for df, label in models:
    print(f"{label}: {df.shape}  → {df.shape[0]} individuals, {df.shape[1]} replications")

# ---------------------------------------------------------------------------
# Metric helpers — aggregate performance
# ---------------------------------------------------------------------------
def _log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def _accuracy(y, p, threshold=None):
    """Use target_rate as threshold if provided, else 0.5."""
    t = args.target_rate if args.target_rate is not None else 0.5
    return np.mean((p >= t).astype(int) == y)

def _auc(y, p):
    return roc_auc_score(y, p)

def _cal_error(y, p):
    return calibration_error(y, p)


def compute_results(df):
    """Returns dict of {metric: (mean, std)} across B replications."""
    B = df.shape[1]
    ll_vals  = [_log_loss(y_true,  df.iloc[:, b].values) for b in range(B)]
    acc_vals = [_accuracy(y_true,  df.iloc[:, b].values) for b in range(B)]
    auc_vals = [_auc(y_true,       df.iloc[:, b].values) for b in range(B)]
    cal_vals = [_cal_error(y_true, df.iloc[:, b].values) for b in range(B)]

    # Individual-level instability — population averages
    epiw_indiv = compute_epiw_individual(df, alpha=args.alpha)  # (n_pop,)
    edfr_indiv = compute_edfr_individual(df, tau=tau)           # (n_pop,)

    return {
        "Log Loss":          (np.mean(ll_vals),  np.std(ll_vals)),
        "Accuracy":          (np.mean(acc_vals), np.std(acc_vals)),
        "AUC":               (np.mean(auc_vals), np.std(auc_vals)),
        "Calibration Error": (np.mean(cal_vals), np.std(cal_vals)),
        "mean ePIW":         (epiw_indiv.mean(), epiw_indiv.std()),
        "mean eDFR":         (edfr_indiv.mean(), edfr_indiv.std()),
    }


def build_table():
    rows = []
    for df, label in models:
        res = compute_results(df)
        rows.append({
            "Model":             label,
            "Log Loss":          f"{res['Log Loss'][0]:.3f} ± {res['Log Loss'][1]:.3f}",
            "Accuracy":          f"{res['Accuracy'][0]:.3f} ± {res['Accuracy'][1]:.3f}",
            "AUC":               f"{res['AUC'][0]:.3f} ± {res['AUC'][1]:.3f}",
            "Calibration Error": f"{res['Calibration Error'][0]:.3f} ± {res['Calibration Error'][1]:.3f}",
            "mean ePIW":         f"{res['mean ePIW'][0]:.3f} ± {res['mean ePIW'][1]:.3f}",
            "mean eDFR":         f"{res['mean eDFR'][0]:.3f} ± {res['mean eDFR'][1]:.3f}",
        })
    return pd.DataFrame(rows).set_index("Model")


def print_table(table_df):
    rate_str = f", rate={args.target_rate}" if args.target_rate is not None else ""
    header = (
        f"\n{'='*90}\n"
        f"  {title}  |  n={args.n}, {args.data_type}{rate_str}\n"
        f"{'='*90}"
    )
    col_header = f"{'Model':<24}{'Log Loss':>18}{'Accuracy':>18}{'AUC':>18}{'Calibration Error':>20}{'mean ePIW':>18}{'mean eDFR':>18}"
    sep = "-" * 88
    print(header)
    print(col_header)
    print(sep)
    for model, row in table_df.iterrows():
        print(
            f"{model:<24}"
            f"{row['Log Loss']:>18}"
            f"{row['Accuracy']:>18}"
            f"{row['AUC']:>18}"
            f"{row['Calibration Error']:>20}"
        )
    print()


def save_table(table_df):
    if not args.save:
        return
    os.makedirs(TABLES_DIR, exist_ok=True)
    path = f"{TABLES_DIR}/{args.data_type}_results_{args.condition}_n{args.n}{rate_tag}.csv"
    table_df.to_csv(path)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Individual-level instability helpers — ePIW and eDFR
# ---------------------------------------------------------------------------

def compute_epiw_individual(df, alpha=0.05):
    """
    ePIW for each individual: width of the central (1-alpha) empirical
    prediction interval across B runs.

    Parameters
    ----------
    df    : DataFrame of shape (n_pop, B), each column = one run's risk vector
    alpha : nominal mis-coverage level (default 0.05 → 95% interval)

    Returns
    -------
    epiw : ndarray of shape (n_pop,)
    """
    preds = df.values  # (n_pop, B)
    lower = np.quantile(preds, alpha / 2,     axis=1)
    upper = np.quantile(preds, 1 - alpha / 2, axis=1)
    return upper - lower


def compute_edfr_individual(df, tau=0.5):
    """
    eDFR for each individual: fraction of distinct run pairs that disagree
    in their induced binary decision at threshold tau.

        eDFR(x_i, tau) = (2 / B(B-1)) * sum_{b < b'} I{d_i^(b) != d_i^(b')}

    For large B this is equivalent to 2 * p * (1 - p) where p = fraction
    of runs classifying individual i as positive, which is used here for
    computational efficiency.

    Parameters
    ----------
    df  : DataFrame of shape (n_pop, B)
    tau : decision threshold

    Returns
    -------
    edfr : ndarray of shape (n_pop,)
    """
    preds    = df.values  # (n_pop, B)
    decisions = (preds >= tau).astype(float)        # (n_pop, B)
    p_pos    = decisions.mean(axis=1)               # fraction of positive decisions per individual
    return 2 * p_pos * (1 - p_pos)                 # exact eDFR = 2p(1-p)


def build_binned_instability_table(bin_width=0.1, alpha=0.05, tau=0.5, bin_on="true"):
    """
    For each model and each risk bin, report:
      - N          : number of individuals in the bin
      - mean ePIW  : average empirical prediction interval width
      - mean eDFR  : average empirical decision flip rate

    Parameters
    ----------
    bin_width : float  — width of each risk bin (default 0.1)
    alpha     : float  — ePIW coverage level
    tau       : float  — eDFR decision threshold
    bin_on    : str    — 'true' to bin by true risk; 'mean_pred' to bin by
                         each model's mean predicted risk

    Returns
    -------
    dict mapping model label → DataFrame with index = bin label,
                                columns = [N, mean_ePIW, mean_eDFR]
    """
    bins       = np.arange(0, 1 + bin_width, bin_width)
    bin_labels = [f"[{bins[k]:.1f}, {bins[k+1]:.1f})" for k in range(len(bins) - 1)]

    results = {}
    for df, label in models:
        epiw = compute_epiw_individual(df, alpha=alpha)  # (n_pop,)
        edfr = compute_edfr_individual(df, tau=tau)      # (n_pop,)

        if bin_on == "true":
            risk_axis = true_risk
        else:  # mean_pred
            risk_axis = df.values.mean(axis=1)

        bin_idx = np.digitize(risk_axis, bins, right=False) - 1
        # Clip to valid range [0, n_bins-1]
        n_bins  = len(bins) - 1
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)

        rows = []
        for k in range(n_bins):
            mask = bin_idx == k
            n_k  = mask.sum()
            if n_k > 0:
                rows.append({
                    "Bin":       bin_labels[k],
                    "N":         int(n_k),
                    "mean_ePIW": epiw[mask].mean(),
                    "mean_eDFR": edfr[mask].mean(),
                })
            else:
                rows.append({
                    "Bin":       bin_labels[k],
                    "N":         0,
                    "mean_ePIW": np.nan,
                    "mean_eDFR": np.nan,
                })

        results[label] = pd.DataFrame(rows).set_index("Bin")

    return results


def print_binned_instability_table(binned_results, bin_width=0.1, alpha=0.05, tau=0.5, bin_on="true"):
    rate_str  = f", rate={args.target_rate}" if args.target_rate is not None else ""
    bin_label = "true risk" if bin_on == "true" else "mean predicted risk"
    header = (
        f"\n{'='*100}\n"
        f"  Binned Instability  |  {title}  |  n={args.n}, {args.data_type}{rate_str}\n"
        f"  alpha={alpha} (ePIW), tau={tau} (eDFR), bin_width={bin_width}, binned on {bin_label}\n"
        f"{'='*100}"
    )
    print(header)

    model_labels = [label for _, label in models]

    # Header row
    col_w = 18
    bin_w = 20
    row_header = f"{'Bin':<{bin_w}}"
    for lbl in model_labels:
        row_header += f"{'ePIW':>{col_w}}{'eDFR':>{col_w}}"
    print(row_header)

    # Sub-header
    sub_header = f"{'':<{bin_w}}"
    for lbl in model_labels:
        sub_header += f"{'(' + lbl + ')':>{col_w * 2}}"
    print(sub_header)
    print("-" * (bin_w + col_w * 2 * len(model_labels)))

    # Get all bin labels from the first model
    first_label  = model_labels[0]
    bin_index    = binned_results[first_label].index.tolist()

    for bin_lbl in bin_index:
        row_str = f"{bin_lbl:<{bin_w}}"
        for lbl in model_labels:
            row_df = binned_results[lbl]
            epiw_val = row_df.loc[bin_lbl, "mean_ePIW"]
            edfr_val = row_df.loc[bin_lbl, "mean_eDFR"]
            n_val    = row_df.loc[bin_lbl, "N"]
            if n_val == 0 or np.isnan(epiw_val):
                row_str += f"{'—':>{col_w}}{'—':>{col_w}}"
            else:
                row_str += f"{epiw_val:>{col_w}.4f}{edfr_val:>{col_w}.4f}"
        print(row_str)
    print()


def save_binned_instability_table(binned_results, bin_width=0.1, alpha=0.05, tau=0.5, bin_on="true"):
    if not args.save:
        return
    os.makedirs(TABLES_DIR, exist_ok=True)
    # Combine all models into a single long-format CSV
    records = []
    for lbl, df_bin in binned_results.items():
        for bin_lbl, row in df_bin.iterrows():
            records.append({
                "Model":     lbl,
                "Bin":       bin_lbl,
                "N":         row["N"],
                "mean_ePIW": row["mean_ePIW"],
                "mean_eDFR": row["mean_eDFR"],
            })
    out_df = pd.DataFrame(records)
    path = (
        f"{TABLES_DIR}/{args.data_type}instability_binned_{args.condition}_n{args.n}"
        f"_alpha{alpha}_bw{bin_width}_{bin_on}{rate_tag}.csv"
    )
    out_df.to_csv(path, index=False)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Run — aggregate performance table
# ---------------------------------------------------------------------------
rate_str = f", rate={args.target_rate}" if args.target_rate is not None else ""
print(f"\n{'#'*72}")
print(f"  Results Table  |  {title}  |  n={args.n}, {args.data_type}{rate_str}")
print(f"{'#'*72}")
table = build_table()
print_table(table)
save_table(table)

# ---------------------------------------------------------------------------
# Run — binned ePIW / eDFR instability table
# ---------------------------------------------------------------------------
print(f"\n{'#'*72}")
print(f"  Binned Instability Table  |  {title}  |  n={args.n}, {args.data_type}{rate_str}")
print(f"{'#'*72}")
binned = build_binned_instability_table(
    bin_width=args.bin_width,
    alpha=args.alpha,
    tau=tau,
    bin_on=args.bin_on,
)
print_binned_instability_table(
    binned,
    bin_width=args.bin_width,
    alpha=args.alpha,
    tau=tau,
    bin_on=args.bin_on,
)
save_binned_instability_table(
    binned,
    bin_width=args.bin_width,
    alpha=args.alpha,
    tau=tau,
    bin_on=args.bin_on,
)

print(f"\nJob completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)