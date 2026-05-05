from ast import parse
import sys
sys.path.insert(0, '/sfs/gpfs/tardis/home/zrc3hc/diagnostics/')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from config import COLORS, set_plot_style
from src import PIW, calibration_error, log_loss_matrix
import argparse
import os
from datetime import datetime
from statsmodels.nonparametric.smoothers_lowess import lowess

print(f"Job started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

set_plot_style()

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Run all diagnostic plots for a given data type and model config.")
parser.add_argument("--data_type",    type=str, choices=["isotropic", "nonlinear"], required=True)
parser.add_argument("--n",            type=int, default=500,   help="Training sample size")
parser.add_argument("--condition",    choices=["Resampled", "Fixed", "Both"], default="Resampled")
parser.add_argument("--target_rate",  type=float, default=None,
                    help="Target event rate used during training e.g. 0.2 or 0.5. Default None = unconstrained.")
parser.add_argument("--save",         action="store_true", help="Save plots to disk")
parser.add_argument("--plots",        nargs="+",
                    choices=["variance", "mse", "logloss", "logloss_overall", "epiw",
                        "calibration", "all", "calibration_band", "calibration_scatter",
                        "epiw_bar", "model_complexity", "logloss_epiw_combined",
                        "logloss_epiw_scatter", "logloss_vs_mse", "logloss_vs_bias",
                        "logloss_vs_variance", "logloss_vs_edfr", "edfr", "edfr_bar", "auc", 
                        "calibration_error", "legend", "unstable_individual_violin", "single_model_individual_violin",
                        "pis_dir", "piw_dir_bar", "piw_dir_stacked", "pi_lens", "piw_edfr_diff_stacked", "piw_edfr_bar_by_condition"],
                    help="Which plots to generate (default: all)")
parser.add_argument("--m",            type=float, default=0.3, help="max_features for RF")
parser.add_argument("--models",       nargs="+",
                    choices=["logistic_lbfgs", "logistic_sgd",
                             "rf_small", "rf_medium", "rf_large",
                             "nn_small", "nn_medium", "nn_large"],
                    default=None,
                    help="Which models to include (default: all)")
parser.add_argument("--focus_model", type=str,
                    choices=["logistic_lbfgs", "logistic_sgd",
                             "rf_small", "rf_medium", "rf_large",
                             "nn_small", "nn_medium", "nn_large"],
                    default=None,
                    help="Model whose ePIW is used to select the most unstable individual. "
                         "Default: average ePIW across all loaded models.")
args = parser.parse_args()

data_type_chosen     = args.data_type
training_sample_size = args.n
plots_requested      = set(args.plots)
run_all              = "all" in plots_requested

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
rate_tag  = f"_rate{args.target_rate}" if args.target_rate is not None else ""

# Population file — uses rate tag to find the right shifted population
pop_rate_tag = f"_rate{args.target_rate}" if args.target_rate is not None else ""

BASE      = "/sfs/gpfs/tardis/home/zrc3hc/diagnostics"
PLOTS_DIR = f"{BASE}/plots/{data_type_chosen}"
window    = 100

# Human-readable rate label for plot titles
rate_label = f"  |  $\\rho$ = {args.target_rate}" if args.target_rate is not None else ""
#suptitle_base = f"{title}\n $n_{{train}}$ = {training_sample_size} | {data_type_chosen}{rate_label}"
suptitle_base = f"$n_{{train}}$ = {training_sample_size} | {data_type_chosen}{rate_label}"
#suptitle_base = f"{data_type_chosen}{rate_label}"
#suptitle_base = f"{data_type_chosen}\n $n_{{train}}$ = {training_sample_size} |{rate_label}"

def _load(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        print(f"WARNING: file not found, skipping — {path}", flush=True)
        return None

# ---------------------------------------------------------------------------
# Data loading
# Filenames mirror the tag convention in run_experiment.py:
#   {tag}_risk{tag2}{tag3}{tag4}{tag5}{tag6}{tag7}.csv
#   tag2 = _mf{max_features}   (RF only)
#   tag3 = _{optimization}     (non-RF)
#   tag4 = _h{h} / _mln{mln}   (NN / RF)
#   tag5 = _ne{n_estimators}   (RF)  -- now fixed at 500
#   tag6 = _mln{max_leaf_nodes} -- split into tag4/tag5 in new scheme, see below
#   tag7 = _rate{target_rate}
# ---------------------------------------------------------------------------
population = pd.read_csv(
    f"{BASE}/data/DGP/{data_type_chosen}/population{pop_rate_tag}.csv"
)

def _rf_path(mln):
    """Build RF result path for a given max_leaf_nodes value."""
    return (
        f"{BASE}/results/{data_type_chosen}/RandomForest/n{training_sample_size}/"
        f"{tag}_risk_mf{args.m}_mln{mln}_ne500{rate_tag}.csv"
    )

def _rf_is_path(mln):
    return (
        f"{BASE}/results/{data_type_chosen}/RandomForest/n{training_sample_size}/"
        f"{tag}_is_risk_mf{args.m}_mln{mln}_ne500{rate_tag}.csv"
    )

logistic_LBFGS       = _load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag}_risk_LBFGS{rate_tag}.csv")
logistic_SGD         = _load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag}_risk_SGD{rate_tag}.csv")
random_forest_small  = _load(_rf_path(10))
#random_forest_medium = _load(_rf_path(100))
random_forest_large  = _load(_rf_path(1000))
NN_1L_small          = _load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag}_risk_SGD_h7{rate_tag}.csv")
#NN_1L_medium         = _load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag}_risk_SGD_h40{rate_tag}.csv")
NN_1L_large          = _load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag}_risk_SGD_h100{rate_tag}.csv")

logistic_LBFGS_is    = _load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag}_is_risk_LBFGS{rate_tag}.csv")
logistic_SGD_is      = _load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag}_is_risk_SGD{rate_tag}.csv")
rf_small_is          = _load(_rf_is_path(10))
#rf_medium_is         = _load(_rf_is_path(100))
rf_large_is          = _load(_rf_is_path(1000))
nn_small_is          = _load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag}_is_risk_SGD_h7{rate_tag}.csv")
#nn_medium_is         = _load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag}_is_risk_SGD_h40{rate_tag}.csv")
nn_large_is          = _load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag}_is_risk_SGD_h100{rate_tag}.csv")

true_risk = population["p"]
y_true    = population["Y"].values

# ---------------------------------------------------------------------------
# Shared model list — all plots iterate over this
# ---------------------------------------------------------------------------
_all_models = [
    (logistic_LBFGS,       "logistic_lbfgs",      "Log-LBFGS"),
    (logistic_SGD,         "logistic_sgd",         "Log-SGD"),
    (random_forest_small,  "random_forest_small",  "RF-S"),
    #(random_forest_medium, "random_forest_medium", "RF-M"),
    (random_forest_large,  "random_forest_large",  "RF-L"),
    (NN_1L_small,          "one_layer_small",      "NN-S"),
    #(NN_1L_medium,         "one_layer_medium",     "NN-M"),
    (NN_1L_large,          "one_layer_large",      "NN-L"),
]

# Transpose loaded files: results are saved (B, n_pop) but plots expect (n_pop, B)
def _transpose_if_needed(df):
    if df is None:
        return None
    # After .T, rows = individuals, columns = replications
    return df.T

models_raw = [(df, ck, lbl) for df, ck, lbl in _all_models]
models = [(df.T if df is not None else None, ck, lbl) for df, ck, lbl in models_raw]
models = [(df, ck, lbl) for df, ck, lbl in models if df is not None]

print("\n--- Load status ---")
for df, ck, lbl in _all_models:
    status = "OK" if df is not None else "MISSING"
    print(f"  {ck:<25} {status}")
print("-------------------\n")

# ---------------------------------------------------------------------------
# In-sample model list
# ---------------------------------------------------------------------------
_all_is_models = [
    (logistic_LBFGS_is, "logistic_lbfgs",      "Log-LBFGS"),
    (logistic_SGD_is,   "logistic_sgd",         "Log-SGD"),
    (rf_small_is,       "random_forest_small",  "RF (mln=10)"),
    #(rf_medium_is,      "random_forest_medium", "RF (mln=50)"),
    (rf_large_is,       "random_forest_large",  "RF (mln=200)"),
    (nn_small_is,       "one_layer_small",      "NN-1L (h=7)"),
    #(nn_medium_is,      "one_layer_medium",     "NN-1L (h=40)"),
    (nn_large_is,       "one_layer_large",      "NN-1L (h=100)"),
]
is_models_raw = [(df.T if df is not None else None, ck, lbl) for df, ck, lbl in _all_is_models]
os_keys   = {ck for _, ck, _ in models}
is_models = [(df, ck, lbl) for df, ck, lbl in is_models_raw if df is not None and ck in os_keys]

MODEL_KEY_MAP = {
    "logistic_lbfgs": "logistic_lbfgs",
    "logistic_sgd":   "logistic_sgd",
    "rf_small":       "random_forest_small",
    "rf_medium":      "random_forest_medium",
    "rf_large":       "random_forest_large",
    "nn_small":       "one_layer_small",
    "nn_medium":      "one_layer_medium",
    "nn_large":       "one_layer_large",
}

if args.models is not None:
    selected_keys = {MODEL_KEY_MAP[m] for m in args.models}
    models    = [(df, ck, lbl) for df, ck, lbl in models    if ck in selected_keys]
    is_models = [(df, ck, lbl) for df, ck, lbl in is_models if ck in selected_keys]
    if not models:
        raise ValueError(
            f"No models matched --models selection: {args.models}\n"
            f"Available keys: {[ck for _, ck, _ in _all_models]}"
        )

# File suffix for saving — encodes condition, n, and rate
file_suffix = f"{args.condition}_n{training_sample_size}{rate_tag}"

def save_fig(fig, filename):
    if args.save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = f"{PLOTS_DIR}/{filename}"
        fig.savefig(path, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved: {path}")
    plt.close(fig)

# ---------------------------------------------------------------------------
# 1. Variance of predictions across replications
# ---------------------------------------------------------------------------
def plot_variance():
    fig, ax = plt.subplots(figsize=(5, 5))
    for df, color_key, label in models:
        var_preds = df.var(axis=1).values
        df_plot = (
            pd.DataFrame({"true_risk": true_risk.values, "var": var_preds})
            .sort_values("true_risk")
        )
        ax.plot(
            df_plot["true_risk"],
            df_plot["var"].rolling(window, center=True).mean(),
            color=COLORS[color_key], label=label, linewidth=1.5,
        )
    ax.set_xlabel("True Risk")
    ax.set_ylabel("Variance of Predictions")
    ax.set_title(f"Prediction Variance\n{suptitle_base}")
    ax.legend()
    plt.tight_layout()
    save_fig(fig, f"variance_{file_suffix}.png")
    print("Variance plot created.")

# ---------------------------------------------------------------------------
# 2. MSE of mean prediction vs. true risk
# ---------------------------------------------------------------------------
def plot_mse():
    fig, ax = plt.subplots(figsize=(5, 5))
    for df, color_key, label in models:
        mean_preds = df.mean(axis=1).values
        mse = (mean_preds - true_risk.values) ** 2
        df_plot = (
            pd.DataFrame({"true_risk": true_risk.values, "mse": mse})
            .sort_values("true_risk")
        )
        ax.plot(
            df_plot["true_risk"],
            df_plot["mse"].rolling(window, center=True).mean(),
            color=COLORS[color_key], label=label, linewidth=1.5,
        )
    ax.set_xlabel("True Risk")
    ax.set_ylabel("MSE")
    ax.set_title(f"MSE of Mean Prediction\n{suptitle_base}")
    ax.legend()
    plt.tight_layout()
    save_fig(fig, f"mse_{file_suffix}.png")
    print("MSE plot created.")

# ---------------------------------------------------------------------------
# 3. Log loss per observation (mean and variance)
# ---------------------------------------------------------------------------
def plot_logloss():
    df_plot = pd.DataFrame({"true_risk": true_risk.values})
    for df, color_key, _ in models:
        ll = log_loss_matrix(df.T)   # log_loss_matrix expects (B, n_pop)
        df_plot[f"ll_mean_{color_key}"] = ll.mean(axis=0).values
        df_plot[f"ll_var_{color_key}"]  = ll.var(axis=0).values
    df_plot = df_plot.sort_values("true_risk")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for df, color_key, label in models:
        axes[0].plot(
            df_plot["true_risk"],
            df_plot[f"ll_mean_{color_key}"].rolling(window, center=True).mean(),
            color=COLORS[color_key], label=label,
        )
        axes[1].plot(
            df_plot["true_risk"],
            df_plot[f"ll_var_{color_key}"].rolling(window, center=True).mean(),
            color=COLORS[color_key], label=label,
        )
    axes[0].set_xlabel("True Risk")
    axes[0].set_ylabel("Avg. Log Loss")
    axes[0].set_title("Average Log Loss")
    axes[0].legend(loc="upper left")
    axes[1].set_xlabel("True Risk")
    axes[1].set_ylabel("Var. of Log Loss")
    axes[1].set_title("Variance of Log Loss")
    axes[1].legend(loc="upper left")
    fig.suptitle(suptitle_base, y=1.02)
    plt.tight_layout()
    save_fig(fig, f"logloss_{file_suffix}.png")
    print("Log loss plot created.")

# ---------------------------------------------------------------------------
# 4. Overall log loss (mean ± SD across replications)
# ---------------------------------------------------------------------------
def plot_logloss_overall():
    def _log_loss_per_run(df):
        """df shape: (n_pop, B). Returns array of shape (B,)."""
        p = df.values.clip(1e-15, 1 - 1e-15)
        ll = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p))
        return ll.mean(axis=0)

    labels, colors, means, sds = [], [], [], []
    for df, color_key, label in models:
        run_ll = _log_loss_per_run(df)
        labels.append(label)
        colors.append(COLORS[color_key])
        means.append(run_ll.mean())
        sds.append(run_ll.std())

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5, 5))

    for i, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(i, mean, yerr=sd, fmt="o", color=color,
                    markersize=8, capsize=4, capthick=1.2,
                    linewidth=1.2, zorder=3)
        ax.text(i, mean + sd + 0.01, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Average Log Loss")
    ax.set_title(f"Average Log Loss by Model\n{suptitle_base}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, 2)
    plt.tight_layout()
    save_fig(fig, f"logloss_overall_{file_suffix}.png")
    print("Overall log loss plot created.")

# ---------------------------------------------------------------------------
# 5. Prediction Interval Width (PIS)
# ---------------------------------------------------------------------------
def plot_epiw():
    df_plot = pd.DataFrame({"true_risk": true_risk.values})

    for df, color_key, _ in models:
        df_plot[color_key] = PIW(df.T).values

    df_plot = df_plot.sort_values("true_risk")
    df_plot["risk_bin"] = (df_plot["true_risk"] // 0.05 * 0.05).round(2)

    df_binned = df_plot.groupby("risk_bin")[[ck for _, ck, _ in models]].mean()

    fig, ax = plt.subplots(figsize=(2, 2))

    for df, color_key, label in models:
        ax.plot(
            df_binned.index,
            df_binned[color_key],
            color=COLORS[color_key],
            linewidth=1.5,
            zorder=3,
            alpha=0.75,
            label=label 
        )

    #ax.set_xlabel("True Risk", fontsize=7)
    ax.set_ylabel("Prediction Interval Width", fontsize=7)
    ax.set_title(f"{suptitle_base}", fontsize=7, pad=7)

    ax.set_ylim(-0.01, 0.8)

    ax.grid(linestyle="--", alpha=0.4)

    ax.tick_params(axis='both', which='major', labelsize=7, length=3, width=0.8)
    ax.tick_params(axis='both', which='minor', labelsize=6, length=2, width=0.6)

    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        
    #ax.legend(fontsize=4, loc="upper right", frameon=True)
    plt.tight_layout(pad=0.1)
    save_fig(fig, f"PIS_{file_suffix}.png")
    print("PIS plot created.")

def plot_epiw_centered():
    n_mods = len(models)
    fig, axes = plt.subplots(1, n_mods, figsize=(4 * n_mods, 4), sharey=False)
    axes = np.atleast_1d(axes)

    for ax, (df, color_key, label) in zip(axes, models):
        color = COLORS[color_key]
        piw   = PIW(df.T).values
        half  = piw / 2.0

        order        = np.argsort(true_risk.values)
        x_sorted     = true_risk.values[order]
        upper_raw    =  half[order]
        lower_raw    = -half[order]

        frac = 0.15
        upper_smooth = lowess(upper_raw, x_sorted, frac=frac, return_sorted=False)
        lower_smooth = lowess(lower_raw, x_sorted, frac=frac, return_sorted=False)

        ax.fill_between(x_sorted, lower_smooth, upper_smooth, color=color, alpha=0.25)
        ax.plot(x_sorted, upper_smooth, color=color, linewidth=1.5)
        ax.plot(x_sorted, lower_smooth, color=color, linewidth=1.5)
        ax.axhline(0,   color=color,  linewidth=0.8, linestyle="--")
        ax.axvline(0.5, color="gray", linewidth=0.6, linestyle=":")

        ax.set_xlabel("True risk")
        ax.set_title(label, color=color)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    axes[0].set_ylabel("Empirical Distribution of Prediction Space")
    fig.suptitle(suptitle_base, y=1.02)
    plt.tight_layout()
    save_fig(fig, f"ePIW_centered_{file_suffix}.png")
    print("ePIW centered plot created.")

# ---------------------------------------------------------------------------
# 6. Calibration plots
# ---------------------------------------------------------------------------


def plot_calibration_scatter():
    n_mods = len(models)
    fig, axes = plt.subplots(1, n_mods, figsize=(4 * n_mods, 4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (df, color_key, label) in zip(axes, models):
        color = COLORS[color_key]
        preds = df.values   # (n_pop, B)
        for b in range(preds.shape[1]):
            ax.scatter(true_risk, preds[:, b], color=color, alpha=0.05, s=1, zorder=2)
        #mean_preds = preds.mean(axis=1)
        #ax.plot(true_risk, mean_preds, color=color, linewidth=2, zorder=4, label="Mean")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"{label}\n$n_{{train}}$ = {training_sample_size}, {data_type_chosen}")
        ax.set_xlabel("True Risk")
        ax.set_ylabel("Predicted Risk")
        ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    save_fig(fig, f"calibration_scatter_{file_suffix}.png")
    print("Calibration scatter plot created.")

# ---------------------------------------------------------------------------
# 7. Average ePIW per model
# ---------------------------------------------------------------------------
def plot_epiw_bar():
    labels, colors, means, sds = [], [], [], []

    for df, color_key, label in models:
        piw = PIW(df.T).values
        labels.append(label)
        colors.append(COLORS[color_key])
        means.append(piw.mean())
        sds.append(piw.std())

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(2.1, 2.1))

    for i, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(
            i, mean,
            yerr=sd,
            fmt="o",
            color=color,
            markersize=3,
            capsize=1.5,
            capthick=1.5,
            linewidth=1.5,
            zorder=3
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)

    ax.set_ylabel("Average PIS", fontsize=8)
    ax.set_title(f"{suptitle_base}", fontsize=8, pad=8)

    ax.set_ylim(-0.01, 0.8)

    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.tick_params(axis='both', which='major', labelsize=8, length=3, width=0.8)
    ax.tick_params(axis='both', which='minor', labelsize=7, length=2, width=0.6)

    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    plt.tight_layout(pad=0.2)
    save_fig(fig, f"epiw_bar_{file_suffix}.png")
    print("ePIW point plot created.")

# ---------------------------------------------------------------------------
# 8. Combined log loss + ePIW
# ---------------------------------------------------------------------------
def plot_logloss_epiw_combined():
    def _log_loss_per_run(df):
        p  = df.values.clip(1e-15, 1 - 1e-15)
        ll = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p))
        return ll.mean(axis=0)

    labels, colors, ll_means, ll_sds, piw_means, piw_sds = [], [], [], [], [], []
    for df, color_key, label in models:
        run_ll = _log_loss_per_run(df)
        ll_means.append(run_ll.mean())
        ll_sds.append(run_ll.std())
        piw = PIW(df.T).values
        piw_means.append(piw.mean())
        piw_sds.append(piw.std())
        labels.append(label)
        colors.append(COLORS[color_key])

    offset = 0.15   # horizontal nudge so log loss and ePIW points don't overlap
    x      = np.arange(len(labels))

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    for i, (color, ll_m, ll_s, piw_m, piw_s) in enumerate(
            zip(colors, ll_means, ll_sds, piw_means, piw_sds)):

        # Log loss — solid marker, left axis
        ax1.errorbar(i - offset, ll_m, yerr=ll_s, fmt="o", color=color,
                     markersize=8, capsize=4, capthick=1.2, linewidth=1.2, zorder=3)
        ax1.text(i - offset, ll_m + ll_s + 0.01, f"{ll_m:.3f}",
                 ha="center", va="bottom", fontsize=8)

        # ePIW — open marker, right axis
        ax2.errorbar(i + offset, piw_m, yerr=piw_s, fmt="s", color=color,
                     markersize=8, capsize=4, capthick=1.2, linewidth=1.2,
                     fillstyle="none", zorder=3)
        ax2.text(i + offset, piw_m + piw_s + max(piw_sds) * 0.03, f"{piw_m:.3f}",
                 ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("Average Log Loss")
    ax2.set_ylabel("Average ePIW")
    ax1.set_title(f"Performance vs Stability by Model\n{suptitle_base}")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    from matplotlib.lines import Line2D
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="gray", linestyle="none",
               markersize=8, label="Log Loss"),
        Line2D([0], [0], marker="s", color="gray", linestyle="none",
               markersize=8, fillstyle="none", label="ePIW"),
    ], loc="upper left")

    plt.tight_layout()
    save_fig(fig, f"logloss_epiw_combined_{file_suffix}.png")
    print("Combined log loss + ePIW plot created.")
    
# ---------------------------------------------------------------------------
# 8b. Scatter: average log loss (x) vs average ePIW (y) — one point per model
# ---------------------------------------------------------------------------
def plot_logloss_epiw_scatter():
    """
    Scatter plot with one point per model.
    x-axis : mean log loss across replications
    y-axis : mean ePIW across individuals and replications
    Error bars show ±1 SD across replications / individuals respectively.
    """
    def _log_loss_per_run(df):
        p  = df.values.clip(1e-15, 1 - 1e-15)
        ll = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p))
        return ll.mean(axis=0)   # shape (B,)

    fig, ax = plt.subplots(figsize=(1.5, 1.5))

    for df, color_key, label in models:
        run_ll  = _log_loss_per_run(df)
        ll_m, ll_s = run_ll.mean(), run_ll.std()

        piw     = PIW(df.T).values
        piw_m, piw_s = piw.mean(), piw.std()

        color = COLORS[color_key]
        ax.errorbar(ll_m, piw_m,
                    xerr=ll_s, yerr=piw_s,
                    fmt="o", color=color,
                    markersize=3, capsize=1.5, capthick=1.5,
                    linewidth=1.5, zorder=3, alpha = 0.9)
        #ax.annotate(label, xy=(ll_m, piw_m),
         #           xytext=(5, 4), textcoords="offset points",
         #           fontsize=8, color=color)

    ax.set_xlabel("Average Log Loss", fontsize = 7)
    #ax.set_ylabel("Average PIS", fontsize = 7)
    ax.set_title(f"{suptitle_base}", fontsize = 7, pad = 7)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_xlim(0.4, 0.8)
    ax.set_ylim(-0.01, 0.8)
    ax.tick_params(axis='both', which='major', labelsize=7, length=3, width=0.8)
    ax.tick_params(axis='both', which='minor', labelsize=6, length=2, width=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    plt.tight_layout(pad = 0.1)
    save_fig(fig, f"logloss_pis_scatter_{file_suffix}.png")
    print("Log loss vs PIS scatter plot created.")


# ---------------------------------------------------------------------------
# 8c. Scatter: avg log loss (x) vs avg MSE (y) — one point per model
# ---------------------------------------------------------------------------
def plot_logloss_vs_mse():
    """Avg log loss (x) vs avg MSE (y) — one point per model."""
    fig, ax = plt.subplots(figsize=(6, 5))

    for df, color_key, label in models:
        # Log loss: mean across individuals, per run → mean ± SD across runs
        p      = df.values.clip(1e-15, 1 - 1e-15)   # (n_pop, B)
        ll_runs = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p)).mean(axis=0)
        ll_m, ll_s = ll_runs.mean(), ll_runs.std()

        # MSE: per run, mean over individuals of (pred - true_risk)²
        mse_runs = ((p - true_risk.values[:, None]) ** 2).mean(axis=0)  # (B,)
        mse_m, mse_s = mse_runs.mean(), mse_runs.std()

        ax.errorbar(ll_m, mse_m,
                    xerr=ll_s, yerr=mse_s,
                    fmt="o", color=COLORS[color_key], label=label,
                    markersize=9, capsize=4, capthick=1.2,
                    linewidth=1.2, zorder=3)

    ax.legend(fontsize=8, loc="best")
    ax.set_xlabel("Average Log Loss")
    ax.set_ylabel("Average MSE")
    ax.set_title(f"Log Loss vs MSE\n{suptitle_base}")
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_fig(fig, f"logloss_vs_mse_{file_suffix}.png")
    print("Log loss vs MSE scatter plot created.")


# ---------------------------------------------------------------------------
# 8d. Scatter: avg log loss (x) vs avg Bias² (y) — one point per model
# ---------------------------------------------------------------------------
def plot_logloss_vs_bias():
    """Avg log loss (x) vs avg Bias² (y) — one point per model."""

    def _log_loss_per_run(df):
        p = df.values.clip(1e-15, 1 - 1e-15)
        ll = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p))
        return ll.mean(axis=0)

    fig, ax = plt.subplots(figsize=(1.5, 1.5))

    rng = np.random.default_rng(0)

    for df, color_key, label in models:
        run_ll = _log_loss_per_run(df)
        ll_m, ll_s = run_ll.mean(), run_ll.std()

        mean_pred = df.mean(axis=1).values
        b2_ind = (mean_pred - true_risk.values) ** 2

        boot = np.array([
            rng.choice(b2_ind, size=len(b2_ind), replace=True).mean()
            for _ in range(200)
        ])

        b2_m, b2_s = b2_ind.mean(), boot.std()

        color = COLORS[color_key]
        ax.errorbar(
            ll_m, b2_m,
            xerr=ll_s, yerr=b2_s,
            fmt="o", color=color,
            markersize=3, capsize=1.5, capthick=1.5,
            linewidth=1.5, zorder=3
        )

    ax.set_xlabel("Average Log Loss", fontsize=7)
    ax.set_ylabel(r"Average Bias$^2$", fontsize=7)
    ax.set_title(f"{suptitle_base}", fontsize=7, pad=7)

    ax.grid(linestyle="--", alpha=0.4)
    ax.set_xlim(0.4, 0.8)
    ax.set_ylim(-0.001, 0.05)

    ax.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    ax.tick_params(axis="both", which="minor", labelsize=6, length=2, width=0.6)

    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    plt.tight_layout(pad=0.1)
    save_fig(fig, f"logloss_vs_bias_{file_suffix}.png")
    print("Log loss vs Bias² scatter plot created.")


# ---------------------------------------------------------------------------
# 8e. Scatter: avg log loss (x) vs avg prediction variance (y) — one point per model
# ---------------------------------------------------------------------------
def plot_logloss_vs_variance():
    """Avg log loss (x) vs avg prediction variance (y) — one point per model."""
    fig, ax = plt.subplots(figsize=(6, 5))

    for df, color_key, label in models:
        # Log loss: mean across individuals, per run → mean ± SD across runs
        p       = df.values.clip(1e-15, 1 - 1e-15)  # (n_pop, B)
        ll_runs = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p)).mean(axis=0)
        ll_m, ll_s = ll_runs.mean(), ll_runs.std()

        # Variance: per-individual variance across runs, averaged over individuals
        var_ind  = df.var(axis=1).values             # (n_pop,)
        var_m, var_s = var_ind.mean(), var_ind.std()

        ax.errorbar(ll_m, var_m,
                    xerr=ll_s, yerr=var_s,
                    fmt="o", color=COLORS[color_key], label=label,
                    markersize=9, capsize=4, capthick=1.2,
                    linewidth=1.2, zorder=3)

    ax.legend(fontsize=8, loc="best")
    ax.set_xlabel("Average Log Loss")
    ax.set_ylabel("Average Prediction Variance")
    ax.set_title(f"Log Loss vs Variance\n{suptitle_base}")
    ax.set_ylim(0, 0.15)
    ax.set_xlim(0, 1.0)
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_fig(fig, f"logloss_vs_variance_{file_suffix}.png")
    print("Log loss vs Variance scatter plot created.")


# ---------------------------------------------------------------------------
# eDFR — Empirical Decision Flip Rate
# ---------------------------------------------------------------------------
def _compute_edfr(df, threshold):
    """
    Compute per-individual eDFR efficiently.

    df shape: (n_pop, B)
    eDFR(i) = 2 * p_i * (1 - p_i)
    where p_i = fraction of runs classifying individual i as positive.
    This is algebraically equivalent to the pairwise disagreement formula.
    """
    decisions = (df.values >= threshold).astype(float)   # (n_pop, B)
    p_pos     = decisions.mean(axis=1)                    # (n_pop,)
    return 2 * p_pos * (1 - p_pos)                       # (n_pop,)


def plot_edfr():
    """eDFR as a function of true risk — one smoothed line per model."""
    tau = args.target_rate if args.target_rate is not None else 0.5

    df_plot = pd.DataFrame({"true_risk": true_risk.values})
    for df, color_key, _ in models:
        df_plot[color_key] = _compute_edfr(df, tau)

    df_plot = df_plot.sort_values("true_risk")
    df_plot["risk_bin"] = (df_plot["true_risk"] // 0.05 * 0.05).round(2)

    df_binned = df_plot.groupby("risk_bin")[[ck for _, ck, _ in models]].mean()

    fig, ax = plt.subplots(figsize=(3.0, 3.0))

    for df, color_key, label in models:
        ax.plot(
            df_binned.index,
            df_binned[color_key],
            color=COLORS[color_key],
            linewidth=1.5,
            zorder=3,
            label=label 
        )

    # threshold line (styled to match subtle grid aesthetic)
    ax.axvline(
        tau,
        color="gray",
        linewidth=1,
        linestyle="--",
        alpha=0.7,
        zorder=2,
        label=f"Threshold"
        )

    ax.set_xlabel("True Risk", fontsize=8)
    ax.set_ylabel("DIR", fontsize=7)
    ax.set_title(f"{suptitle_base}", fontsize=7, pad=7)

    ax.set_ylim(-0.01, 0.55)
    ax.set_xlim(0, 1)

    ax.grid(linestyle="--", alpha=0.4)

    ax.tick_params(axis='both', which='major', labelsize=7, length=3, width=0.8)
    ax.tick_params(axis='both', which='minor', labelsize=6, length=2, width=0.6)
    
    ax.legend(fontsize=6, loc="upper right", frameon=True)

    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    plt.tight_layout(pad=0.1)
    save_fig(fig, f"DIR_{file_suffix}.png")
    print("DIR plot created.")


def plot_edfr_bar():
    """Average eDFR per model — point plot."""
    tau = args.target_rate if args.target_rate is not None else 0.5

    labels, colors, means, sds = [], [], [], []
    for df, color_key, label in models:
        edfr = _compute_edfr(df, tau)
        labels.append(label)
        colors.append(COLORS[color_key])
        means.append(edfr.mean())
        sds.append(edfr.std())

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5, 5))
    for i, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(i, mean, yerr=sd, fmt="o", color=color,
                    markersize=8, capsize=4, capthick=1.2,
                    linewidth=1.2, zorder=3)
        ax.text(i, mean + sd + max(sds) * 0.03, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Average eDFR")
    ax.set_title(f"Average eDFR by Model  (τ = {tau})\n{suptitle_base}")
    ax.set_ylim(0, max(m + s for m, s in zip(means, sds)) * 1.2)
    ax.grid(axis="y", linewidth=0.5, alpha=0.5, zorder=1)
    plt.tight_layout()
    save_fig(fig, f"eDFR_bar_{file_suffix}.png")
    print("eDFR point plot created.")

# ---------------------------------------------------------------------------
# 9. Model complexity
# ---------------------------------------------------------------------------
def plot_model_complexity():
    model_info = [
        ("Log-LBFGS",    51,   "Statistical"),
        ("Log-SGD",      51,   "Statistical"),
        ("RF-S",  10,   "Machine Learning"),
        ("NN-S",  365,  "Machine Learning"),
        ("RF-M",  100,   "Machine Learning"),
        ("NN-M", 2081, "Machine Learning"),
        ("RF-L",  1000,  "Machine Learning"),
        ("NN-L",5201, "Machine Learning"),
    ]

    df_complexity = pd.DataFrame(model_info, columns=["Model", "Parameters", "Family"])
    df_complexity = df_complexity.sort_values("Parameters")

    color_lookup = {
        "Log-LBFGS":     COLORS["logistic_lbfgs"],
        "Log-SGD":       COLORS["logistic_sgd"],
        "RF-S":   COLORS["random_forest_small"],
        "RF-M":   COLORS["random_forest_medium"],
        "RF-L":  COLORS["random_forest_large"],
        "NN-S":   COLORS["one_layer_small"],
        "NN-M":  COLORS["one_layer_medium"],
        "NN-L": COLORS["one_layer_large"],
    }

    colors_c = [color_lookup[m] for m in df_complexity["Model"]]
    x = np.arange(len(df_complexity))

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, fam in enumerate(df_complexity["Family"]):
        shade = "gray" if fam == "Statistical" else "blue"
        ax.axvspan(i - 0.5, i + 0.5, color=shade, alpha=0.06, zorder=0)
    bars = ax.bar(x, df_complexity["Parameters"], color=colors_c, width=0.65, zorder=2)
    for i, val in enumerate(df_complexity["Parameters"]):
        ax.text(i, val * 1.08, f"{val:,}", ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(df_complexity["Model"], rotation=20, ha="right")
    ax.set_ylabel("Number of Parameters (log scale)")
    ax.set_title(f"Model Complexity by Parameter Count\n{suptitle_base}")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    plt.tight_layout()
    save_fig(fig, f"model_complexity_{file_suffix}.png")
    print("Model complexity plot created.")

# ---------------------------------------------------------------------------
# 10. ROC / AUC curve per model
# ---------------------------------------------------------------------------
def plot_auc():
    """
    Plot the mean ROC curve for each model (averaged predictions across
    replications evaluated against y_true), with AUC annotated in the legend.
    """
    from sklearn.metrics import roc_curve, auc as sklearn_auc

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC = 0.50)")

    for df, color_key, label in models:
        # Use mean predicted probability across replications
        mean_preds = df.mean(axis=1).values
        fpr, tpr, _ = roc_curve(y_true, mean_preds)
        auc_val = sklearn_auc(fpr, tpr)
        ax.plot(fpr, tpr, color=COLORS[color_key], linewidth=1.8,
                label=f"{label}  (AUC = {auc_val:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"ROC Curve by Model\n{suptitle_base}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_fig(fig, f"auc_{file_suffix}.png")
    print("AUC plot created.")


# ---------------------------------------------------------------------------
# 11. Calibration error per model (ECE, mean ± SD across replications)
# ---------------------------------------------------------------------------
def plot_calibration_error():
    """
    For each model compute the Expected Calibration Error (ECE) on every
    replication separately, then show mean ± SD across replications as a
    point plot.

    ECE = sum_k (|bin_k| / n) * |mean_predicted_k - mean_observed_k|
    using 10 equal-width bins.
    """
    def _ece_single(y, phat, n_bins=10):
        """ECE for one replication."""
        bins  = np.linspace(0, 1, n_bins + 1)
        ece   = 0.0
        n     = len(y)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (phat >= lo) & (phat < hi)
            if mask.sum() == 0:
                continue
            ece += mask.sum() / n * abs(phat[mask].mean() - y[mask].mean())
        return ece

    labels, colors, means, sds = [], [], [], []
    for df, color_key, label in models:
        preds = df.values          # (n_pop, B)
        ece_runs = np.array([
            _ece_single(y_true, preds[:, b])
            for b in range(preds.shape[1])
        ])
        labels.append(label)
        colors.append(COLORS[color_key])
        means.append(ece_runs.mean())
        sds.append(ece_runs.std())

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5, 5))

    for i, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(i, mean, yerr=sd, fmt="o", color=color,
                    markersize=8, capsize=4, capthick=1.2,
                    linewidth=1.2, zorder=3)
        ax.text(i, mean + sd + max(sds) * 0.03, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title(f"Calibration Error by Model\n{suptitle_base}")
    ax.set_ylim(0, max(m + s for m, s in zip(means, sds)) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    plt.tight_layout()
    save_fig(fig, f"calibration_error_{file_suffix}.png")
    print("Calibration error plot created.")


def plot_logloss_vs_edfr():
    """Avg log loss (x) vs avg eDFR (y) — one point per model, with legend."""
    tau = args.target_rate if args.target_rate is not None else 0.5

    def _log_loss_per_run(df):
        p  = df.values.clip(1e-15, 1 - 1e-15)
        ll = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p))
        return ll.mean(axis=0)   # (B,)

    fig, ax = plt.subplots(figsize=(6, 5))

    for df, color_key, label in models:
        run_ll      = _log_loss_per_run(df)
        ll_m, ll_s  = run_ll.mean(), run_ll.std()

        edfr        = _compute_edfr(df, tau)     # (n_pop,)
        edfr_m, edfr_s = edfr.mean(), edfr.std()

        ax.errorbar(ll_m, edfr_m,
                    xerr=ll_s, yerr=edfr_s,
                    fmt="o", color=COLORS[color_key], label=label,
                    markersize=9, capsize=4, capthick=1.2,
                    linewidth=1.2, zorder=3)

    ax.legend(fontsize=8, loc="best")
    ax.set_xlabel("Average Log Loss")
    ax.set_ylabel(f"Average eDFR  (τ = {tau})")
    ax.set_title(f"Log Loss vs eDFR\n{suptitle_base}")
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_fig(fig, f"logloss_vs_edfr_{file_suffix}.png")
    print("Log loss vs eDFR scatter plot created.")

####
# Legend
####

def plot_legend():
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0], [0],
            color=COLORS[color_key],
            linewidth=1.5,
            label=label
        )
        for _, color_key, label in models
    ]

    fig, ax = plt.subplots(figsize=(2.5, 0.5))
    ax.axis("off")

    ax.legend(
        handles=handles,
        loc="center",
        ncol=len(handles),
        frameon=False,
        fontsize=7,
        handlelength=1.5,
        columnspacing=0.8
    )

    plt.tight_layout(pad=0.1)
    save_fig(fig, f"legend_{file_suffix}.png")
    print("Legend plot created.")
    
    
def plot_unstable_individual_violin():
    """
    Identify the single most unstable individual by ePIW from a chosen model
    (--focus_model) or by mean ePIW across all loaded models (default).
    Draw a violin per model showing the distribution of predicted risk across B runs.
    """
    # ---- settings ----
    n_indiv = 1
    tau     = args.target_rate if args.target_rate is not None else 0.5
    # ------------------

    # Determine which model's ePIW to rank by
    if args.focus_model is not None:
        focus_key = MODEL_KEY_MAP[args.focus_model]
        focus_match = [(df, ck, lbl) for df, ck, lbl in models if ck == focus_key]
        if not focus_match:
            raise ValueError(
                f"--focus_model '{args.focus_model}' was not found among loaded models. "
                f"Available: {[ck for _, ck, _ in models]}"
            )
        focus_df, _, focus_lbl = focus_match[0]
        mean_piw = PIW(focus_df.T).values   # (n_pop,)
        rank_note = f"ranked by ePIW of {focus_lbl}"
    else:
        #piw_stack = np.stack(
        #    [PIW(df.T).values for df, _, _ in models], axis=1   # (n_pop, n_models)
        #)
        #mean_piw  = piw_stack.mean(axis=1)
        #rank_note = "ranked by mean ePIW across all models"
        print('pick one')

    top_idx = np.argsort(mean_piw)[::-1][:n_indiv]

    # Gather prediction arrays per model
    violin_data, violin_labels, violin_colors = [], [], []
    for df, color_key, label in models:
        preds    = df.values[top_idx, :]   # (n_indiv, B)
        pred_vec = preds.mean(axis=0)      # (B,)
        violin_data.append(pred_vec)
        violin_labels.append(label)
        violin_colors.append(COLORS[color_key])

    true_risk_focal = true_risk.values[top_idx].mean()

    fig, ax = plt.subplots(figsize=(len(models) * 0.9 + 1.0, 3.5))

    parts = ax.violinplot(
        violin_data,
        positions=np.arange(len(models)),
        showmedians=True,
        showextrema=True,
        widths=0.65,
    )

    for body, color in zip(parts["bodies"], violin_colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.55)

    for partname in ("cbars", "cmins", "cmaxes", "cmedians"):
        if partname in parts:
            parts[partname].set_color("black")
            parts[partname].set_linewidth(0.8)

    ax.axhline(tau, color="gray", linewidth=1, linestyle="--", alpha=0.7,
               label=f"Decision threshold (τ = {tau})", zorder=2)
    ax.axhline(true_risk_focal, color="black", linewidth=1.2, linestyle=":",
               label=f"True risk = {true_risk_focal:.3f}", zorder=3)

    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(violin_labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Predicted Risk", fontsize=8)
    ax.set_ylim(-0.02, 1.02)

    title_suffix = (
        f"Top-{n_indiv} individuals (avg)" if n_indiv > 1
        else f"Individual #{top_idx[0]}  |  true risk = {true_risk_focal:.3f}"
    )
    ax.set_title(
        f"Prediction Distribution — Most Unstable\n{suptitle_base}\n"
        f"{title_suffix}  ({rank_note})",
        fontsize=8, pad=6
    )

    #ax.legend(fontsize=7, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    plt.tight_layout(pad=0.3)
    save_fig(fig, f"unstable_individual_violin_{file_suffix}.png")
    print("Unstable individual violin plot created.")

def plot_single_model_individual_violin():
    """
    Intro-style violin plot for one individual and one hardcoded model.

    Shows the distribution of predicted risks across B pipeline instantiations
    for a single individual under one model.
    """

    # ------------------------------------------------------------
    # HARDCODE THESE
    # ------------------------------------------------------------
    model_to_plot = "nn_large"   # options: logistic_lbfgs, logistic_sgd,
                                # rf_small, rf_medium, rf_large,
                                # nn_small, nn_medium, nn_large

    individual_idx = None       # set to an integer if you want a specific patient
                                # otherwise None selects most unstable individual
                                # within the chosen model

    tau = args.target_rate if args.target_rate is not None else 0.5
    # ------------------------------------------------------------

    focus_key = MODEL_KEY_MAP[model_to_plot]

    focus_match = [(df, ck, lbl) for df, ck, lbl in models if ck == focus_key]
    if not focus_match:
        raise ValueError(
            f"model_to_plot='{model_to_plot}' was not found among loaded models. "
            f"Available models: {[ck for _, ck, _ in models]}"
        )

    df, color_key, label = focus_match[0]

    # Select individual
    if individual_idx is None:
        piw = PIW(df.T).values
        individual_idx = int(np.argmax(piw))

    pred_vec = df.values[individual_idx, :]  # predictions across B runs
    true_risk_i = true_risk.values[individual_idx]

    fig, ax = plt.subplots(figsize=(1.7, 2.4))

    parts = ax.violinplot(
        [pred_vec],
        positions=[0],
        showmedians=True,
        showextrema=True,
        widths=0.55,
    )

    color = COLORS[color_key]

    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.65)

    for partname in ("cbars", "cmins", "cmaxes", "cmedians"):
        if partname in parts:
            parts[partname].set_color("black")
            parts[partname].set_linewidth(0.8)

    ax.axhline(
        tau,
        color="gray",
        linewidth=1,
        linestyle="--",
        alpha=0.8,
        zorder=2,
    )

    ax.axhline(
        true_risk_i,
        color="black",
        linewidth=1.1,
        linestyle=":",
        alpha=0.9,
        zorder=3,
    )

    ax.set_xticks([0])
    ax.set_xticklabels([label], fontsize=7)
    ax.set_ylabel("Predicted Risk", fontsize=8)
    ax.set_ylim(-0.02, 1.02)

    ax.set_title(
        f"Single-patient prediction instability\n"
        f"{label}, individual {individual_idx}",
        fontsize=8,
        pad=6,
    )

    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)

    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    plt.tight_layout(pad=0.25)
    save_fig(fig, f"single_model_individual_violin_{model_to_plot}_{file_suffix}.png")
    print("Single-model individual violin plot created.")
    
    
# ---------------------------------------------------------------------------
# PIW + DIR combined panel (one call, both rows)
# ---------------------------------------------------------------------------
def plot_pis_dir():
    """
    2-row panel: PIW (top) and DIR (bottom) vs. true risk.
    Columns mirror the four conditions shown in Figure 2:
        isotropic ρ=0.5 | isotropic ρ=0.2 | nonlinear ρ=0.5 | nonlinear ρ=0.2

    Each column is loaded from the pre-computed binned CSV whose filename
    follows the same convention as the rest of the pipeline:
        {dgp}instability_binned_{condition}_n{n}_alpha0.05_bw0.1_true_rate{rate}.csv

    The currently-active data_type / condition / n / rate_tag determine which
    column is "live"; the others are loaded from their respective binned files
    if they exist, or left blank with an annotation.
    """
    import matplotlib.ticker as ticker
    from matplotlib.lines import Line2D

    tau = args.target_rate if args.target_rate is not None else 0.5

    # ------------------------------------------------------------------ #
    # Helper: parse bin label → midpoint x-value                          #
    # ------------------------------------------------------------------ #
    def _bin_mid(s):
        s = s.strip("[]()").replace(" ", "")
        lo, hi = s.split(",")
        return (float(lo) + float(hi)) / 2.0

    # ------------------------------------------------------------------ #
    # Helper: load a binned CSV for any dgp/rate combination              #
    # ------------------------------------------------------------------ #
    def _load_binned(dgp, rate):
        fname = (
            f"{BASE}/{dgp}instability_binned"
            f"_{args.condition}_n{training_sample_size}"
            f"_alpha0.05_bw0.1_true_rate{rate}.csv"
        )
        # Also try inside a per-dgp plots sub-directory (common layout)
        alt = (
            f"{BASE}/results/{dgp}/"
            f"{dgp}instability_binned"
            f"_{args.condition}_n{training_sample_size}"
            f"_alpha0.05_bw0.1_true_rate{rate}.csv"
        )
        for path in (fname, alt):
            if os.path.exists(path) and os.path.getsize(path) > 0:
                df = pd.read_csv(path)
                df["x"] = df["Bin"].apply(_bin_mid)
                return df
        return None

    # ------------------------------------------------------------------ #
    # Column definitions                                                   #
    # ------------------------------------------------------------------ #
    col_specs = [
        ("isotropic", 0.5),
        ("isotropic", 0.2),
        ("nonlinear", 0.5),
        ("nonlinear", 0.2),
    ]

    fig, axes = plt.subplots(
        2, 4,
        figsize=(9, 4.0),
        sharex=True,
    )

    model_labels = [lbl for _, _, lbl in models]
    model_keys   = [ck  for _, ck, _ in models]

    # ------------------------------------------------------------------ #
    # Draw each panel                                                      #
    # ------------------------------------------------------------------ #
    for col_idx, (dgp, rate) in enumerate(col_specs):
        binned = _load_binned(dgp, rate)
        col_tau = rate   # threshold = prevalence throughout

        col_title = (
            f"{dgp}\n"
            r"$n_\mathrm{train}$" + f" = {training_sample_size}"
            r"  |  $\rho$ = " + str(rate)
        )

        for row_idx, (metric, ylabel, ylim) in enumerate([
            ("mean_ePIW", "PIW", (0.0, 0.80)),
            ("mean_eDFR", "DIR", (0.0, 0.55)),
        ]):
            ax = axes[row_idx, col_idx]

            # Decision threshold
            ax.axvline(col_tau, color="gray", linewidth=0.8,
                       linestyle="--", alpha=0.6, zorder=1)

            if binned is None:
                ax.text(0.5, 0.5, "data unavailable",
                        ha="center", va="center", fontsize=7,
                        transform=ax.transAxes, color="gray", style="italic")
            else:
                for ck, lbl in zip(model_keys, model_labels):
                    # Map internal color key → display label used in binned CSV
                    label_in_csv = lbl   # binned CSV uses display labels
                    sub = binned[binned["Model"] == label_in_csv].sort_values("x")
                    if sub.empty:
                        continue
                    ax.plot(
                        sub["x"].values,
                        sub[metric].values,
                        color=COLORS[ck],
                        linewidth=1.1,
                        label=lbl,
                        zorder=3,
                    )

            # Axes styling — matches the small-panel aesthetic in plot_epiw / plot_edfr
            ax.set_xlim(0, 1)
            ax.set_ylim(*ylim)
            ax.grid(linestyle="--", alpha=0.35, linewidth=0.5)
            ax.tick_params(axis="both", which="major",
                           labelsize=6.5, length=2.5, width=0.7)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)

            ax.yaxis.set_major_locator(ticker.MultipleLocator(0.25))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.125))
            ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))

            if row_idx == 0:
                ax.set_title(col_title, fontsize=7.5, pad=4)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            if row_idx == 1:
                ax.set_xlabel("True Risk", fontsize=7.5)
                


    # ------------------------------------------------------------------ #
    # Shared legend                                                        #
    # ------------------------------------------------------------------ #
    legend_handles = [
        Line2D([0], [0], color=COLORS[ck], linewidth=1.5, label=lbl)
        for ck, lbl in zip(model_keys, model_labels)
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        fontsize=7,
        frameon=False,
        handlelength=1.6,
        columnspacing=0.9,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(title, fontsize=9, y=1.01, fontweight="normal")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    save_fig(fig, f"PIS_DIR_{file_suffix}.png")
    print("PIW + DIR panel created.")
    
def plot_piw_dir_bar():
    """
    Side-by-side bar plot comparing average PIW and average DIR per model.
    Left y-axis: PIW. Right y-axis: DIR.
    """
    tau = args.target_rate if args.target_rate is not None else 0.5

    labels, colors = [], []
    piw_means, piw_sds = [], []
    dir_means, dir_sds = [], []

    for df, color_key, label in models:
        piw = PIW(df.T).values
        edfr = _compute_edfr(df, tau)

        labels.append(label)
        colors.append(COLORS[color_key])
        piw_means.append(piw.mean())
        piw_sds.append(piw.std())
        dir_means.append(edfr.mean())
        dir_sds.append(edfr.std())

    n = len(labels)
    x = np.arange(n)
    bar_w = 0.35

    fig, ax1 = plt.subplots(figsize=(2.5, 2.5))
    ax2 = ax1.twinx()

    for i, (color, pm, ps, dm, ds) in enumerate(
            zip(colors, piw_means, piw_sds, dir_means, dir_sds)):

        # PIS bar — solid fill, left axis
        ax1.bar(
            x[i] - bar_w / 2, pm,
            width=bar_w, color=color, alpha=0.85,
            #yerr=ps, #capsize=3, #error_kw={"linewidth": 0.8},
            zorder=3, label=labels[i] if i == 0 else "_nolegend_"
        )

        # DIR bar — hatched, right axis
        ax2.bar(
            x[i] + bar_w / 2, dm,
            width=bar_w, color=color, alpha=0.45,
            hatch="///", #yerr=ds, capsize=3,
            #error_kw={"linewidth": 0.8},
            zorder=3
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
    ax1.set_ylabel("Average PIW", fontsize=7)
    ax2.set_ylabel(f"Average DIR  (τ = {tau})", fontsize=7)
    ax1.set_ylim(0, 0.5)
    ax2.set_ylim(0, 0.5)
    ax1.set_title(f"{suptitle_base}", fontsize=7, pad=7)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)

    ax1.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    ax2.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    for spine in ax1.spines.values():
        spine.set_linewidth(0.5)

    # Legend: model colors + metric patterns
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    color_handles = [Patch(facecolor=c, label=lbl) for c, lbl in zip(colors, labels)]
    metric_handles = [
        Patch(facecolor="gray", alpha=0.85, label="PIW (solid)"),
        Patch(facecolor="gray", alpha=0.45, hatch="///", label="DIR (hatched)"),
    ]
    #ax1.legend(
      #  handles=color_handles + metric_handles,
     #   fontsize=7, loc="upper left",
      #  framealpha=0.7, ncol=2
    #)

    plt.tight_layout(pad=0.2)
    save_fig(fig, f"piw_dir_bar_{file_suffix}.png")
    print("PIW vs DIR bar plot created.")
    
def plot_piw_dir_stacked():
    """
    Stacked plot:
    Top: PIW vs true risk
    Bottom: DIR vs true risk
    """

    tau = args.target_rate if args.target_rate is not None else 0.5

    # ---------- Prepare PIW ----------
    df_plot_piw = pd.DataFrame({"true_risk": true_risk.values})
    for df, color_key, _ in models:
        df_plot_piw[color_key] = PIW(df.T).values

    df_plot_piw = df_plot_piw.sort_values("true_risk")
    df_plot_piw["risk_bin"] = (df_plot_piw["true_risk"] // 0.1 * 0.1).round(2)
    df_binned_piw = df_plot_piw.groupby("risk_bin")[[ck for _, ck, _ in models]].mean()

    # ---------- Prepare DIR ----------
    df_plot_dir = pd.DataFrame({"true_risk": true_risk.values})
    for df, color_key, _ in models:
        df_plot_dir[color_key] = _compute_edfr(df, tau)

    df_plot_dir = df_plot_dir.sort_values("true_risk")
    df_plot_dir["risk_bin"] = (df_plot_dir["true_risk"] // 0.1 * 0.1).round(2)
    df_binned_dir = df_plot_dir.groupby("risk_bin")[[ck for _, ck, _ in models]].mean()

    # ---------- Create figure ----------
    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(1.75, 3.2),
        sharex=True
    )

    # ---------- Top: PIW ----------
    for df, color_key, label in models:
        ax1.plot(
            df_binned_piw.index,
            df_binned_piw[color_key],
            color=COLORS[color_key],
            linewidth=1.5,
            alpha=0.75,
            zorder=3
        )

    #ax1.set_ylabel("PIW", fontsize=7)
    ax1.set_ylim(-0.01, 0.8)
    ax1.grid(linestyle="--", alpha=0.4)

    # Remove x labels on top plot
    #ax1.tick_params(axis='x', labelbottom=False)

    # ---------- Bottom: DIR ----------
    for df, color_key, label in models:
        ax2.plot(
            df_binned_dir.index,
            df_binned_dir[color_key],
            color=COLORS[color_key],
            linewidth=1.5,
            zorder=3,
            label=label
        )

    ax2.axvline(
        tau,
        color="gray",
        linewidth=1,
        linestyle="--",
        alpha=0.7,
        zorder=2
    )

    ax2.set_xlabel("True Risk", fontsize=7)
    #ax2.set_ylabel("DIR", fontsize=7)
    ax2.set_ylim(-0.01, 0.55)
    ax2.set_xlim(0, 1)
    ax2.grid(linestyle="--", alpha=0.4)

    # ---------- Shared styling ----------
    for ax in (ax1, ax2):
        ax.tick_params(axis='both', which='major', labelsize=7, length=3, width=0.8)
        ax.tick_params(axis='both', which='minor', labelsize=6, length=2, width=0.6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

    # Optional: remove y tick labels on top for cleaner look
    ax1.tick_params(axis='y', labelleft=False)
    ax2.tick_params(axis='y', labelleft=False)

    # ---------- Legend (bottom only) ----------
    #ax2.legend(fontsize=6, loc="upper right", frameon=False)

    # ---------- Title ----------
    fig.suptitle(f"{suptitle_base}", fontsize=7)

    plt.tight_layout(pad=0.2)
    save_fig(fig, f"PIW_DIR_stacked_{file_suffix}.png")
    print("Stacked PIW + DIR plot created.")

# ---------------------------------------------------------------------------
# Prediction Interval Lens plot (single model)
# ---------------------------------------------------------------------------
def plot_pi_lens():
    """
    Lens plot: individuals sorted by their mean predicted risk (x-axis).
    For each individual a dot marks the mean prediction across B runs and a
    vertical error bar spans [alpha/2, 1-alpha/2] quantiles — the empirical
    prediction interval.  A dashed vertical line marks the decision threshold τ.
    An annotation arrow identifies the region of widest intervals (near τ).

    Settings
    --------
    model_to_plot : str
        Internal model key.  Default is 'nn_small'.
    alpha : float
        Coverage probability for the interval (default 0.05 → 95 % PI).
    n_display : int
        Number of individuals to plot (subsampled evenly).  Use None for all.
    tau : float
        Decision threshold (defaults to args.target_rate or 0.5).
    """

    # ---- settings -------------------------------------------------------
    model_to_plot = "nn_small"   # default model
    alpha         = 0.05         # 95 % prediction interval
    n_display     = 100          # individuals shown; None = all
    tau           = args.target_rate if args.target_rate is not None else 0.5
    # ---------------------------------------------------------------------

    focus_key = MODEL_KEY_MAP[model_to_plot]
    focus_match = [(df, ck, lbl) for df, ck, lbl in models if ck == focus_key]
    if not focus_match:
        raise ValueError(
            f"plot_pi_lens: model_to_plot='{model_to_plot}' not found among loaded models. "
            f"Available: {[ck for _, ck, _ in models]}"
        )
    df, color_key, label = focus_match[0]

    preds = df.values                          # (n_pop, B)
    mean_pred = preds.mean(axis=1)             # (n_pop,)
    lo        = np.quantile(preds, alpha / 2,     axis=1)
    hi        = np.quantile(preds, 1 - alpha / 2, axis=1)

    # Sort individuals by their mean predicted risk (developed-model order)
    order   = np.argsort(mean_pred)
    x_vals  = mean_pred[order]
    lo_vals = lo[order]
    hi_vals = hi[order]

    # Optional subsampling
    if n_display is not None and n_display < len(order):
        idx     = np.round(np.linspace(0, len(order) - 1, n_display)).astype(int)
        x_vals  = x_vals[idx]
        lo_vals = lo_vals[idx]
        hi_vals = hi_vals[idx]

    color = COLORS[color_key]

    fig, ax = plt.subplots(figsize=(6.5, 2.0))

    # Error bars (PI) — drawn first so dots sit on top
    ax.errorbar(
        x_vals,
        x_vals,                            # y centre = x (diagonal reference)
        yerr=[x_vals - lo_vals, hi_vals - x_vals],
        fmt="none",
        ecolor=color,
        elinewidth=0.6,
        alpha=0.55,
        zorder=2,
    )

    # Dots for mean prediction
    ax.scatter(
        x_vals, x_vals,
        s=4, color=color, zorder=3, linewidths=0, label = "mean prediction"
    )

    # Decision threshold
    ax.axhline(tau, color="gray", linewidth=0.9, linestyle=":",
               alpha=0.85, zorder=4, label = "threshold")
    #ax.text(tau + 0.01, 0.97, r"$\tau$",
     #       transform=ax.get_xaxis_transform(),
     #       fontsize=7, va="top", color="gray")

    # Annotation: widest-interval region near τ
    # Find individual with largest PI width
    piw_vals     = hi_vals - lo_vals
    widest_idx   = int(np.argmax(piw_vals))
    widest_x     = x_vals[widest_idx]
    widest_hi    = hi_vals[widest_idx]

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("reference risk", fontsize=7)
    ax.set_ylabel("predicted risk across model refits", fontsize=7)

    ax.tick_params(axis="both", which="major", labelsize=6.5, length=2.5, width=0.7)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        
    ax.legend(fontsize=6, loc="lower right", frameon=True)
    fig.suptitle(f"Prediction instability across model retrainings with fixed training data", fontsize=10)
    plt.tight_layout(pad=0.2)
    save_fig(fig, f"pi_lens_{model_to_plot}_{file_suffix}.png")
    print("Prediction interval lens plot created.")
    
def plot_piw_edfr_diff_stacked():
    """
    Stacked plot showing the DIFFERENCE (Resampled - Fixed) in ePIW and eDFR
    vs true risk, binned by true risk.

    Top:    ΔePIW = ePIW_Resampled - ePIW_Fixed
    Bottom: ΔeDFR = eDFR_Resampled - eDFR_Fixed

    Positive values indicate the Resampled condition has MORE instability.
    """

    tau_thresh = args.target_rate if args.target_rate is not None else 0.5

    # ------------------------------------------------------------------
    # Helper: load a risk matrix (n_pop, B) for a given tag
    # ------------------------------------------------------------------
    def _load_tag(tag_str):
        """Return dict {color_key: DataFrame (n_pop, B)} for one condition tag."""
        def rf_path(mln):
            return (
                f"{BASE}/results/{data_type_chosen}/RandomForest/n{training_sample_size}/"
                f"{tag_str}_risk_mf{args.m}_mln{mln}_ne500{rate_tag}.csv"
            )

        raw = [
            (_load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag_str}_risk_LBFGS{rate_tag}.csv"),     "logistic_lbfgs"),
            (_load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag_str}_risk_SGD{rate_tag}.csv"),       "logistic_sgd"),
            (_load(rf_path(10)),                                                                                                   "random_forest_small"),
            #(_load(rf_path(100)),                                                                                                  "random_forest_medium"),
            (_load(rf_path(1000)),                                                                                                 "random_forest_large"),
            (_load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag_str}_risk_SGD_h7{rate_tag}.csv"),  "one_layer_small"),
            #(_load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag_str}_risk_SGD_h40{rate_tag}.csv"), "one_layer_medium"),
            (_load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag_str}_risk_SGD_h100{rate_tag}.csv"),"one_layer_large"),
        ]
        # Transpose to (n_pop, B) and keep only models present in the active `models` list
        active_keys = {ck for _, ck, _ in models}
        return {
            ck: df.T
            for df, ck in raw
            if df is not None and ck in active_keys
        }

    data_R = _load_tag("R")  # Resampled
    data_F = _load_tag("F")  # Fixed

    # Only keep models present in both conditions
    common_keys = set(data_R) & set(data_F)
    active_models = [(df, ck, lbl) for df, ck, lbl in models if ck in common_keys]

    if not active_models:
        print("WARNING: No models found in both Resampled and Fixed conditions — skipping diff plot.")
        return

    # ------------------------------------------------------------------
    # Compute per-individual ePIW and eDFR for each condition, then diff
    # ------------------------------------------------------------------
    df_piw = pd.DataFrame({"true_risk": true_risk.values})
    df_edfr = pd.DataFrame({"true_risk": true_risk.values})

    for _, ck, _ in active_models:
        epiw_R = PIW(data_R[ck].T).values          # PIW expects (B, n_pop)
        epiw_F = PIW(data_F[ck].T).values
        df_piw[ck] = epiw_R - epiw_F

        edfr_R = _compute_edfr(data_R[ck], tau_thresh)
        edfr_F = _compute_edfr(data_F[ck], tau_thresh)
        df_edfr[ck] = edfr_R - edfr_F

    # Bin by true risk
    for df_plot in (df_piw, df_edfr):
        df_plot.sort_values("true_risk", inplace=True)
        df_plot["risk_bin"] = (df_plot["true_risk"] // 0.1 * 0.1).round(2)

    active_keys     = [ck for _, ck, _ in active_models]
    df_binned_piw   = df_piw.groupby("risk_bin")[active_keys].mean()
    df_binned_edfr  = df_edfr.groupby("risk_bin")[active_keys].mean()

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(1.75, 3.2), sharex=True)

    for _, ck, _ in active_models:
        ax1.plot(
            df_binned_piw.index,
            df_binned_piw[ck],
            color=COLORS[ck],
            linewidth=1.5,
            alpha=0.75,
            zorder=3,
        )
        ax2.plot(
            df_binned_edfr.index,
            df_binned_edfr[ck],
            color=COLORS[ck],
            linewidth=1.5,
            zorder=3,
            label=next(lbl for _, k, lbl in active_models if k == ck),
        )

    # Zero-reference line so the subtraction reads clearly
    for ax in (ax1, ax2):
        ax.axhline(0, color="black", linewidth=0.7, linestyle="-", alpha=0.5, zorder=2)
        ax.grid(linestyle="--", alpha=0.4)
        ax.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
        ax.tick_params(axis="both", which="minor", labelsize=6, length=2, width=0.6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        ax.tick_params(axis="y", labelleft=False)

    # Decision threshold line on eDFR panel
    ax2.axvline(
        tau_thresh,
        color="gray",
        linewidth=1,
        linestyle="--",
        alpha=0.7,
        zorder=2,
    )

    ax2.set_xlabel("True Risk", fontsize=7)
    ax2.set_xlim(0, 1)

    fig.suptitle(
        f"{data_type_chosen}\n$n_{{train}}$ = {training_sample_size}{rate_label}\n"
        r"$\Delta$ = Resampled $-$ Fixed",
        fontsize=7,
    )

    plt.tight_layout(pad=0.2)
    save_fig(fig, f"PIW_eDFR_diff_stacked_{file_suffix}.png")
    print("Diff stacked ePIW + eDFR plot created.")
    
def plot_piw_edfr_bar_by_condition():
    """
    Grouped bar plot with x-axis = condition (Resampled vs Fixed).
    Within each condition, one bar cluster per model.
    Solid bars = ePIW (left axis), hatched bars = eDFR (right axis).
    """
    tau_thresh = args.target_rate if args.target_rate is not None else 0.5

    # ------------------------------------------------------------------
    # Load both conditions unconditionally
    # ------------------------------------------------------------------
    def _load_condition(tag_str):
        def rf_path(mln):
            return (
                f"{BASE}/results/{data_type_chosen}/RandomForest/n{training_sample_size}/"
                f"{tag_str}_risk_mf{args.m}_mln{mln}_ne500{rate_tag}.csv"
            )
        raw = [
            (_load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag_str}_risk_LBFGS{rate_tag}.csv"),      "logistic_lbfgs"),
            (_load(f"{BASE}/results/{data_type_chosen}/Logistic/n{training_sample_size}/{tag_str}_risk_SGD{rate_tag}.csv"),        "logistic_sgd"),
            (_load(rf_path(10)),                                                                                                    "random_forest_small"),
            #(_load(rf_path(100)),                                                                                                   "random_forest_medium"),
            (_load(rf_path(1000)),                                                                                                  "random_forest_large"),
            (_load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag_str}_risk_SGD_h7{rate_tag}.csv"),   "one_layer_small"),
            #(_load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag_str}_risk_SGD_h40{rate_tag}.csv"),  "one_layer_medium"),
            (_load(f"{BASE}/results/{data_type_chosen}/OneLayerNN/n{training_sample_size}/{tag_str}_risk_SGD_h100{rate_tag}.csv"), "one_layer_large"),
        ]
        active_keys = {ck for _, ck, _ in models}
        return {ck: df.T for df, ck in raw if df is not None and ck in active_keys}

    data_R = _load_condition("R")
    data_F = _load_condition("F")

    common_keys  = set(data_R) & set(data_F)
    active_models = [(df, ck, lbl) for df, ck, lbl in models if ck in common_keys]

    if not active_models:
        print("WARNING: No models found in both conditions — skipping.")
        return

    # ------------------------------------------------------------------
    # Compute means for each condition × model × metric
    # ------------------------------------------------------------------
    conditions = [("Resampled", data_R), ("Fixed", data_F)]
    n_cond     = len(conditions)
    n_models   = len(active_models)

    # Layout: conditions are the two major x groups, models are clustered within
    group_gap  = 0.6          # extra space between condition groups
    bar_w      = 0.08         # width of each individual bar
    pair_gap   = 0.02         # gap between the PIW and eDFR bar of a pair
    model_gap  = 0.05         # gap between model pairs within a group

    # Compute x positions
    pair_width  = bar_w * 2 + pair_gap
    model_step  = pair_width + model_gap
    group_width = n_models * model_step

    group_centers = [0, group_width + group_gap]
    x_positions   = {}   # (cond_idx, model_idx) -> (x_piw, x_edfr)
    for ci in range(n_cond):
        for mi in range(n_models):
            base = group_centers[ci] + mi * model_step
            x_positions[(ci, mi)] = (base, base + bar_w + pair_gap)

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(3.5, 2.5))
    ax2 = ax1.twinx()

    for ci, (cond_label, data_dict) in enumerate(conditions):
        for mi, (_, ck, label) in enumerate(active_models):
            color  = COLORS[ck]
            df_mat = data_dict[ck]          # (n_pop, B)

            piw_vals  = PIW(df_mat.T).values
            edfr_vals = _compute_edfr(df_mat, tau_thresh)

            x_piw, x_edfr = x_positions[(ci, mi)]

            ax1.bar(x_piw,  piw_vals.mean(),  width=bar_w, color=color,
                    alpha=0.85, zorder=3)
            ax2.bar(x_edfr, edfr_vals.mean(), width=bar_w, color=color,
                    alpha=0.45, hatch="///", zorder=3)

    # ------------------------------------------------------------------
    # x-axis ticks — one label per condition, centred on its group
    # ------------------------------------------------------------------
    cond_tick_x = [
        group_centers[ci] + (group_width - model_step) / 2
        for ci in range(n_cond)
    ]
    ax1.set_xticks(cond_tick_x)
    ax1.set_xticklabels(["Resampled", "Fixed"], fontsize=7)

    # Minor ticks to separate models within each group (optional guide lines)
    minor_ticks = [
        group_centers[ci] + mi * model_step + pair_width / 2
        for ci in range(n_cond)
        for mi in range(n_models)
    ]

    # ------------------------------------------------------------------
    # Axes styling
    # ------------------------------------------------------------------
    ax1.set_ylabel("Average ePIW", fontsize=7)
    ax2.set_ylabel(f"Average eDFR  (τ = {tau_thresh})", fontsize=7)
    ax1.set_ylim(0, 0.5)
    ax2.set_ylim(0, 0.5)
    ax1.set_xlim(group_centers[0] - model_step * 0.5,
                 group_centers[1] + group_width - model_step * 0.5)
    ax1.set_title(f"{suptitle_base}", fontsize=7, pad=7)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax1.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    ax2.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    for spine in ax1.spines.values():
        spine.set_linewidth(0.5)

    # Vertical divider between condition groups
    mid_x = (group_centers[0] + group_width + group_centers[1]) / 2
    ax1.axvline(mid_x, color="gray", linewidth=0.6, linestyle="--", alpha=0.5, zorder=1)

    # ------------------------------------------------------------------
    # Legend: model colours + metric patterns
    # ------------------------------------------------------------------
    from matplotlib.patches import Patch
    color_handles = [
        Patch(facecolor=COLORS[ck], label=lbl) for _, ck, lbl in active_models
    ]
    metric_handles = [
        Patch(facecolor="gray", alpha=0.85,             label="ePIW (solid)"),
        Patch(facecolor="gray", alpha=0.45, hatch="///", label="eDFR (hatched)"),
    ]
    #ax1.legend(
    #    handles=color_handles + metric_handles,
    #    fontsize=5.5, loc="upper right", framealpha=0.7, ncol=2,
    #)

    plt.tight_layout(pad=0.2)
    save_fig(fig, f"piw_edfr_bar_by_condition_{file_suffix}.png")
    print("Condition-grouped ePIW/eDFR bar plot created.")

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
plot_map = {
    "variance":              plot_variance,
    "mse":                   plot_mse,
    "logloss":               plot_logloss,
    "logloss_overall":       plot_logloss_overall,
    "epiw":                  plot_epiw,
    "epiw_bar":              plot_epiw_bar,
    "calibration_scatter":   plot_calibration_scatter,
    "model_complexity":      plot_model_complexity,
    "logloss_epiw_combined":  plot_logloss_epiw_combined,
    "logloss_epiw_scatter":   plot_logloss_epiw_scatter,
    "logloss_vs_mse":         plot_logloss_vs_mse,
    "logloss_vs_bias":        plot_logloss_vs_bias,
    "logloss_vs_variance":    plot_logloss_vs_variance,
    "logloss_vs_edfr":        plot_logloss_vs_edfr,
    "edfr":              plot_edfr,
    "edfr_bar":          plot_edfr_bar,
    "auc":               plot_auc,
    "calibration_error": plot_calibration_error,
    "legend": plot_legend,
    "unstable_individual_violin": plot_unstable_individual_violin,
    "pis_dir": plot_pis_dir,
    "piw_dir_bar": plot_piw_dir_bar,
    "single_model_individual_violin": plot_single_model_individual_violin,
    "piw_dir_stacked": plot_piw_dir_stacked,
    "pi_lens": plot_pi_lens,
    "piw_edfr_diff_stacked": plot_piw_edfr_diff_stacked,
    "piw_edfr_bar_by_condition": plot_piw_edfr_bar_by_condition,
    }

for name, fn in plot_map.items():
    if run_all or name in plots_requested:
        print(f"\n--- Generating: {name} ---", flush=True)
        fn()

print(f"\nJob completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)