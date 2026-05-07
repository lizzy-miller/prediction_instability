import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from config import COLORS, set_plot_style
from src import PIW, log_loss_matrix
from paths import results_dir, data_dir, plots_dir
import argparse
import os
from datetime import datetime
from statsmodels.nonparametric.smoothers_lowess import lowess

print(f"Job started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

set_plot_style()

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Run diagnostic plots for a given data type and model config.")
parser.add_argument("--data_type",   type=str, choices=["isotropic", "nonlinear"], required=True)
parser.add_argument("--n",           type=int, default=500,  help="Training sample size")
parser.add_argument("--condition",   choices=["Resampled", "Fixed", "Both"], default="Resampled")
parser.add_argument("--target_rate", type=float, default=None,
                    help="Target event rate e.g. 0.2 or 0.5. Default None = unconstrained.")
parser.add_argument("--save",        action="store_true", help="Save plots to disk")
parser.add_argument("--plots",       nargs="+",
                    choices=["variance", "mse", "logloss", "logloss_overall", "epiw",
                             "epiw_bar", "logloss_epiw_combined", "logloss_epiw_scatter",
                             "logloss_vs_mse", "logloss_vs_bias", "logloss_vs_variance",
                             "logloss_vs_edfr", "edfr", "edfr_bar", "auc", "legend",
                             "pis_dir", "piw_dir_bar", "piw_dir_stacked", "pi_lens",
                             "piw_edfr_diff_stacked", "piw_edfr_bar_by_condition",
                             "individual_instability_portrait", "all"],
                    help="Which plots to generate (default: all)")
parser.add_argument("--m",           type=float, default=0.3, help="max_features for RF")
parser.add_argument("--models",      nargs="+",
                    choices=["logistic_lbfgs", "logistic_sgd",
                             "rf_small", "rf_medium", "rf_large",
                             "nn_small", "nn_medium", "nn_large"],
                    default=None, help="Which models to include (default: all)")
parser.add_argument("--focus_model", type=str,
                    choices=["logistic_lbfgs", "logistic_sgd",
                             "rf_small", "rf_medium", "rf_large",
                             "nn_small", "nn_medium", "nn_large"],
                    default=None,
                    help="Model whose ePIW selects the most unstable individual.")
args = parser.parse_args()

data_type_chosen     = args.data_type
training_sample_size = args.n
plots_requested      = set(args.plots)
run_all              = "all" in plots_requested

CONDITION_MAP = {"Resampled": ("R", "Resampled Training Data"),
                 "Fixed":     ("F", "Fixed Training Data"),
                 "Both":      ("B", "Resampled & Varying Seed")}
if args.condition not in CONDITION_MAP:
    raise NotImplementedError(f"Condition '{args.condition}' not supported.")
tag, title = CONDITION_MAP[args.condition]

rate_tag      = f"_rate{args.target_rate}" if args.target_rate is not None else ""
rate_label    = f"  |  $\\rho$ = {args.target_rate}" if args.target_rate is not None else ""
suptitle_base = f"$n_{{train}}$ = {training_sample_size} | {data_type_chosen}{rate_label}"
tau_default   = args.target_rate if args.target_rate is not None else 0.5

PLOTS_DIR = plots_dir(data_type_chosen)
window    = 100

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _load(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        print(f"WARNING: file not found, skipping — {path}", flush=True)
        return None


def _rf_path(tag_str, mln, is_sample=False):
    prefix = f"{tag_str}_{'is_' if is_sample else ''}risk"
    return results_dir(
        data_type_chosen, "RandomForest", f"n{training_sample_size}",
        f"{prefix}_mf{args.m}_mln{mln}_ne500{rate_tag}.csv"
    )


def _load_condition_tag(tag_str):
    """Return dict {color_key: DataFrame (n_pop, B)} for the given condition tag."""
    raw = [
        (_load(results_dir(data_type_chosen, "Logistic", f"n{training_sample_size}",
                           f"{tag_str}_risk_LBFGS{rate_tag}.csv")),      "logistic_lbfgs"),
        (_load(results_dir(data_type_chosen, "Logistic", f"n{training_sample_size}",
                           f"{tag_str}_risk_SGD{rate_tag}.csv")),        "logistic_sgd"),
        (_load(_rf_path(tag_str, 10)),                                    "random_forest_small"),
        (_load(_rf_path(tag_str, 1000)),                                  "random_forest_large"),
        (_load(results_dir(data_type_chosen, "OneLayerNN", f"n{training_sample_size}",
                           f"{tag_str}_risk_SGD_h7{rate_tag}.csv")),     "one_layer_small"),
        (_load(results_dir(data_type_chosen, "OneLayerNN", f"n{training_sample_size}",
                           f"{tag_str}_risk_SGD_h100{rate_tag}.csv")),   "one_layer_large"),
    ]
    active_keys = {ck for _, ck, _ in models} if 'models' in dir() else None
    return {
        ck: df.T
        for df, ck in raw
        if df is not None and (active_keys is None or ck in active_keys)
    }

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
population = pd.read_csv(data_dir("DGP", data_type_chosen, f"population{rate_tag}.csv"))
true_risk  = population["p"]
y_true     = population["Y"].values

_all_models = [
    (_load(results_dir(data_type_chosen, "Logistic",   f"n{training_sample_size}", f"{tag}_risk_LBFGS{rate_tag}.csv")),      "logistic_lbfgs",     "Log-LBFGS"),
    (_load(results_dir(data_type_chosen, "Logistic",   f"n{training_sample_size}", f"{tag}_risk_SGD{rate_tag}.csv")),        "logistic_sgd",       "Log-SGD"),
    (_load(_rf_path(tag, 10)),                                                                                                 "random_forest_small","RF-S"),
    (_load(_rf_path(tag, 1000)),                                                                                               "random_forest_large","RF-L"),
    (_load(results_dir(data_type_chosen, "OneLayerNN", f"n{training_sample_size}", f"{tag}_risk_SGD_h7{rate_tag}.csv")),     "one_layer_small",    "NN-S"),
    (_load(results_dir(data_type_chosen, "OneLayerNN", f"n{training_sample_size}", f"{tag}_risk_SGD_h100{rate_tag}.csv")),   "one_layer_large",    "NN-L"),
]

_all_is_models = [
    (_load(results_dir(data_type_chosen, "Logistic",   f"n{training_sample_size}", f"{tag}_is_risk_LBFGS{rate_tag}.csv")),   "logistic_lbfgs",     "Log-LBFGS"),
    (_load(results_dir(data_type_chosen, "Logistic",   f"n{training_sample_size}", f"{tag}_is_risk_SGD{rate_tag}.csv")),     "logistic_sgd",       "Log-SGD"),
    (_load(_rf_path(tag, 10,   is_sample=True)),                                                                               "random_forest_small","RF (mln=10)"),
    (_load(_rf_path(tag, 1000, is_sample=True)),                                                                               "random_forest_large","RF (mln=200)"),
    (_load(results_dir(data_type_chosen, "OneLayerNN", f"n{training_sample_size}", f"{tag}_is_risk_SGD_h7{rate_tag}.csv")),  "one_layer_small",    "NN-1L (h=7)"),
    (_load(results_dir(data_type_chosen, "OneLayerNN", f"n{training_sample_size}", f"{tag}_is_risk_SGD_h100{rate_tag}.csv")),"one_layer_large",    "NN-1L (h=100)"),
]

models = [(df.T, ck, lbl) for df, ck, lbl in _all_models if df is not None]

print("\n--- Load status ---")
for df, ck, lbl in _all_models:
    print(f"  {ck:<25} {'OK' if df is not None else 'MISSING'}")
print("-------------------\n")

os_keys   = {ck for _, ck, _ in models}
is_models = [(df.T, ck, lbl) for df, ck, lbl in _all_is_models
             if df is not None and ck in os_keys]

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

file_suffix = f"{args.condition}_n{training_sample_size}{rate_tag}"

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def save_fig(fig, filename):
    if args.save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = os.path.join(PLOTS_DIR, filename)
        fig.savefig(path, dpi=300, bbox_inches="tight", transparent=True)
        print(f"Saved: {path}")
    plt.close(fig)


def _log_loss_per_run(df):
    """df shape: (n_pop, B). Returns (B,) array of mean log loss per run."""
    p  = df.values.clip(1e-15, 1 - 1e-15)
    ll = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p))
    return ll.mean(axis=0)


def _compute_edfr(df, threshold):
    """df shape: (n_pop, B). Returns (n_pop,) eDFR."""
    p_pos = (df.values >= threshold).astype(float).mean(axis=1)
    return 2 * p_pos * (1 - p_pos)


def _style_ax(ax, major_size=7, minor_size=6):
    """Apply the standard small-panel tick and spine styling."""
    ax.tick_params(axis="both", which="major", labelsize=major_size, length=3, width=0.8)
    ax.tick_params(axis="both", which="minor", labelsize=minor_size, length=2, width=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)


def _bin_by_risk(df_plot, keys, bin_size=0.05):
    """Sort by true_risk, assign risk_bin, return groupby mean."""
    df_plot = df_plot.sort_values("true_risk")
    df_plot["risk_bin"] = (df_plot["true_risk"] // bin_size * bin_size).round(2)
    return df_plot.groupby("risk_bin")[keys].mean()


def _model_legend_handles():
    return [Line2D([0], [0], color=COLORS[ck], linewidth=1.5, label=lbl)
            for _, ck, lbl in models]


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------
def plot_variance():
    fig, ax = plt.subplots(figsize=(5, 5))
    for df, ck, label in models:
        df_plot = (pd.DataFrame({"true_risk": true_risk.values, "var": df.var(axis=1).values})
                   .sort_values("true_risk"))
        ax.plot(df_plot["true_risk"], df_plot["var"].rolling(window, center=True).mean(),
                color=COLORS[ck], label=label, linewidth=1.5)
    ax.set_xlabel("True Risk")
    ax.set_ylabel("Variance of Predictions")
    ax.set_title(f"Prediction Variance\n{suptitle_base}")
    ax.legend()
    plt.tight_layout()
    save_fig(fig, f"variance_{file_suffix}.png")
    print("Variance plot created.")


def plot_mse():
    fig, ax = plt.subplots(figsize=(5, 5))
    for df, ck, label in models:
        mse = (df.mean(axis=1).values - true_risk.values) ** 2
        df_plot = (pd.DataFrame({"true_risk": true_risk.values, "mse": mse})
                   .sort_values("true_risk"))
        ax.plot(df_plot["true_risk"], df_plot["mse"].rolling(window, center=True).mean(),
                color=COLORS[ck], label=label, linewidth=1.5)
    ax.set_xlabel("True Risk")
    ax.set_ylabel("MSE")
    ax.set_title(f"MSE of Mean Prediction\n{suptitle_base}")
    ax.legend()
    plt.tight_layout()
    save_fig(fig, f"mse_{file_suffix}.png")
    print("MSE plot created.")


def plot_logloss():
    df_plot = pd.DataFrame({"true_risk": true_risk.values})
    for df, ck, _ in models:
        ll = log_loss_matrix(df.T)
        df_plot[f"ll_mean_{ck}"] = ll.mean(axis=0).values
        df_plot[f"ll_var_{ck}"]  = ll.var(axis=0).values
    df_plot = df_plot.sort_values("true_risk")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for df, ck, label in models:
        axes[0].plot(df_plot["true_risk"],
                     df_plot[f"ll_mean_{ck}"].rolling(window, center=True).mean(),
                     color=COLORS[ck], label=label)
        axes[1].plot(df_plot["true_risk"],
                     df_plot[f"ll_var_{ck}"].rolling(window, center=True).mean(),
                     color=COLORS[ck], label=label)
    for ax, ylabel, t in zip(axes, ["Avg. Log Loss", "Var. of Log Loss"],
                              ["Average Log Loss", "Variance of Log Loss"]):
        ax.set_xlabel("True Risk")
        ax.set_ylabel(ylabel)
        ax.set_title(t)
        ax.legend(loc="upper left")
    fig.suptitle(suptitle_base, y=1.02)
    plt.tight_layout()
    save_fig(fig, f"logloss_{file_suffix}.png")
    print("Log loss plot created.")


def plot_logloss_overall():
    labels, colors, means, sds = [], [], [], []
    for df, ck, label in models:
        run_ll = _log_loss_per_run(df)
        labels.append(label); colors.append(COLORS[ck])
        means.append(run_ll.mean()); sds.append(run_ll.std())

    fig, ax = plt.subplots(figsize=(5, 5))
    for i, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(i, mean, yerr=sd, fmt="o", color=color,
                    markersize=8, capsize=4, capthick=1.2, linewidth=1.2, zorder=3)
        ax.text(i, mean + sd + 0.01, f"{mean:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Average Log Loss")
    ax.set_title(f"Average Log Loss by Model\n{suptitle_base}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, 2)
    plt.tight_layout()
    save_fig(fig, f"logloss_overall_{file_suffix}.png")
    print("Overall log loss plot created.")


def plot_epiw():
    keys     = [ck for _, ck, _ in models]
    df_plot  = pd.DataFrame({"true_risk": true_risk.values,
                              **{ck: PIW(df.T).values for df, ck, _ in models}})
    df_binned = _bin_by_risk(df_plot, keys)

    fig, ax = plt.subplots(figsize=(2, 2))
    for df, ck, label in models:
        ax.plot(df_binned.index, df_binned[ck], color=COLORS[ck],
                linewidth=1.5, zorder=3, alpha=0.75, label=label)
    ax.set_ylabel("Prediction Interval Width", fontsize=7)
    ax.set_title(suptitle_base, fontsize=7, pad=7)
    ax.set_ylim(-0.01, 0.8)
    ax.grid(linestyle="--", alpha=0.4)
    _style_ax(ax)
    plt.tight_layout(pad=0.1)
    save_fig(fig, f"PIS_{file_suffix}.png")
    print("PIS plot created.")


def plot_epiw_bar():
    labels, colors, means, sds = [], [], [], []
    for df, ck, label in models:
        piw = PIW(df.T).values
        labels.append(label); colors.append(COLORS[ck])
        means.append(piw.mean()); sds.append(piw.std())

    fig, ax = plt.subplots(figsize=(2.1, 2.1))
    for i, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(i, mean, yerr=sd, fmt="o", color=color,
                    markersize=3, capsize=1.5, capthick=1.5, linewidth=1.5, zorder=3)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Average PIS", fontsize=8)
    ax.set_title(suptitle_base, fontsize=8, pad=8)
    ax.set_ylim(-0.01, 0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    _style_ax(ax, major_size=8, minor_size=7)
    plt.tight_layout(pad=0.2)
    save_fig(fig, f"epiw_bar_{file_suffix}.png")
    print("ePIW point plot created.")


def plot_logloss_epiw_combined():
    labels, colors, ll_means, ll_sds, piw_means, piw_sds = [], [], [], [], [], []
    for df, ck, label in models:
        run_ll = _log_loss_per_run(df)
        piw    = PIW(df.T).values
        labels.append(label);        colors.append(COLORS[ck])
        ll_means.append(run_ll.mean()); ll_sds.append(run_ll.std())
        piw_means.append(piw.mean()); piw_sds.append(piw.std())

    offset = 0.15
    x      = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    for i, (color, ll_m, ll_s, piw_m, piw_s) in enumerate(
            zip(colors, ll_means, ll_sds, piw_means, piw_sds)):
        ax1.errorbar(i - offset, ll_m, yerr=ll_s, fmt="o", color=color,
                     markersize=8, capsize=4, capthick=1.2, linewidth=1.2, zorder=3)
        ax1.text(i - offset, ll_m + ll_s + 0.01, f"{ll_m:.3f}",
                 ha="center", va="bottom", fontsize=8)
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
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="gray", linestyle="none", markersize=8, label="Log Loss"),
        Line2D([0], [0], marker="s", color="gray", linestyle="none", markersize=8,
               fillstyle="none", label="ePIW"),
    ], loc="upper left")
    plt.tight_layout()
    save_fig(fig, f"logloss_epiw_combined_{file_suffix}.png")
    print("Combined log loss + ePIW plot created.")


def plot_logloss_epiw_scatter():
    fig, ax = plt.subplots(figsize=(1.5, 1.5))
    for df, ck, _ in models:
        run_ll = _log_loss_per_run(df)
        piw    = PIW(df.T).values
        ax.errorbar(run_ll.mean(), piw.mean(),
                    xerr=run_ll.std(), yerr=piw.std(),
                    fmt="o", color=COLORS[ck],
                    markersize=3, capsize=1.5, capthick=1.5, linewidth=1.5, zorder=3, alpha=0.9)
    ax.set_xlabel("Average Log Loss", fontsize=7)
    ax.set_title(suptitle_base, fontsize=7, pad=7)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_xlim(0.4, 0.8)
    ax.set_ylim(-0.01, 0.8)
    _style_ax(ax)
    plt.tight_layout(pad=0.1)
    save_fig(fig, f"logloss_pis_scatter_{file_suffix}.png")
    print("Log loss vs PIS scatter plot created.")


def plot_logloss_vs_mse():
    fig, ax = plt.subplots(figsize=(6, 5))
    for df, ck, label in models:
        p        = df.values.clip(1e-15, 1 - 1e-15)
        ll_runs  = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p)).mean(axis=0)
        mse_runs = ((p - true_risk.values[:, None]) ** 2).mean(axis=0)
        ax.errorbar(ll_runs.mean(), mse_runs.mean(),
                    xerr=ll_runs.std(), yerr=mse_runs.std(),
                    fmt="o", color=COLORS[ck], label=label,
                    markersize=9, capsize=4, capthick=1.2, linewidth=1.2, zorder=3)
    ax.legend(fontsize=8, loc="best")
    ax.set_xlabel("Average Log Loss")
    ax.set_ylabel("Average MSE")
    ax.set_title(f"Log Loss vs MSE\n{suptitle_base}")
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_fig(fig, f"logloss_vs_mse_{file_suffix}.png")
    print("Log loss vs MSE scatter plot created.")


def plot_logloss_vs_bias():
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(1.5, 1.5))
    for df, ck, _ in models:
        run_ll    = _log_loss_per_run(df)
        b2_ind    = (df.mean(axis=1).values - true_risk.values) ** 2
        boot_std  = np.array([rng.choice(b2_ind, size=len(b2_ind), replace=True).mean()
                               for _ in range(200)]).std()
        ax.errorbar(run_ll.mean(), b2_ind.mean(),
                    xerr=run_ll.std(), yerr=boot_std,
                    fmt="o", color=COLORS[ck],
                    markersize=3, capsize=1.5, capthick=1.5, linewidth=1.5, zorder=3)
    ax.set_xlabel("Average Log Loss", fontsize=7)
    ax.set_ylabel(r"Average Bias$^2$", fontsize=7)
    ax.set_title(suptitle_base, fontsize=7, pad=7)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_xlim(0.4, 0.8)
    ax.set_ylim(-0.001, 0.05)
    _style_ax(ax)
    plt.tight_layout(pad=0.1)
    save_fig(fig, f"logloss_vs_bias_{file_suffix}.png")
    print("Log loss vs Bias² scatter plot created.")


def plot_logloss_vs_variance():
    fig, ax = plt.subplots(figsize=(6, 5))
    for df, ck, label in models:
        p       = df.values.clip(1e-15, 1 - 1e-15)
        ll_runs = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p)).mean(axis=0)
        var_ind = df.var(axis=1).values
        ax.errorbar(ll_runs.mean(), var_ind.mean(),
                    xerr=ll_runs.std(), yerr=var_ind.std(),
                    fmt="o", color=COLORS[ck], label=label,
                    markersize=9, capsize=4, capthick=1.2, linewidth=1.2, zorder=3)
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


def plot_edfr():
    keys     = [ck for _, ck, _ in models]
    df_plot  = pd.DataFrame({"true_risk": true_risk.values,
                              **{ck: _compute_edfr(df, tau_default) for df, ck, _ in models}})
    df_binned = _bin_by_risk(df_plot, keys)

    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    for df, ck, label in models:
        ax.plot(df_binned.index, df_binned[ck], color=COLORS[ck],
                linewidth=1.5, zorder=3, label=label)
    ax.axvline(tau_default, color="gray", linewidth=1, linestyle="--",
               alpha=0.7, zorder=2, label="Threshold")
    ax.set_xlabel("True Risk", fontsize=8)
    ax.set_ylabel("DIR", fontsize=7)
    ax.set_title(suptitle_base, fontsize=7, pad=7)
    ax.set_ylim(-0.01, 0.55)
    ax.set_xlim(0, 1)
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend(fontsize=6, loc="upper right", frameon=True)
    _style_ax(ax)
    plt.tight_layout(pad=0.1)
    save_fig(fig, f"DIR_{file_suffix}.png")
    print("DIR plot created.")


def plot_edfr_bar():
    labels, colors, means, sds = [], [], [], []
    for df, ck, label in models:
        edfr = _compute_edfr(df, tau_default)
        labels.append(label); colors.append(COLORS[ck])
        means.append(edfr.mean()); sds.append(edfr.std())

    fig, ax = plt.subplots(figsize=(5, 5))
    for i, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(i, mean, yerr=sd, fmt="o", color=color,
                    markersize=8, capsize=4, capthick=1.2, linewidth=1.2, zorder=3)
        ax.text(i, mean + sd + max(sds) * 0.03, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Average eDFR")
    ax.set_title(f"Average eDFR by Model  (τ = {tau_default})\n{suptitle_base}")
    ax.set_ylim(0, max(m + s for m, s in zip(means, sds)) * 1.2)
    ax.grid(axis="y", linewidth=0.5, alpha=0.5, zorder=1)
    plt.tight_layout()
    save_fig(fig, f"eDFR_bar_{file_suffix}.png")
    print("eDFR point plot created.")


def plot_auc():
    from sklearn.metrics import roc_curve, auc as sklearn_auc
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC = 0.50)")
    for df, ck, label in models:
        mean_preds = df.mean(axis=1).values
        fpr, tpr, _ = roc_curve(y_true, mean_preds)
        ax.plot(fpr, tpr, color=COLORS[ck], linewidth=1.8,
                label=f"{label}  (AUC = {sklearn_auc(fpr, tpr):.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(f"ROC Curve by Model\n{suptitle_base}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_fig(fig, f"auc_{file_suffix}.png")
    print("AUC plot created.")


def plot_logloss_vs_edfr():
    fig, ax = plt.subplots(figsize=(6, 5))
    for df, ck, label in models:
        run_ll = _log_loss_per_run(df)
        edfr   = _compute_edfr(df, tau_default)
        ax.errorbar(run_ll.mean(), edfr.mean(),
                    xerr=run_ll.std(), yerr=edfr.std(),
                    fmt="o", color=COLORS[ck], label=label,
                    markersize=9, capsize=4, capthick=1.2, linewidth=1.2, zorder=3)
    ax.legend(fontsize=8, loc="best")
    ax.set_xlabel("Average Log Loss")
    ax.set_ylabel(f"Average eDFR  (τ = {tau_default})")
    ax.set_title(f"Log Loss vs eDFR\n{suptitle_base}")
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_fig(fig, f"logloss_vs_edfr_{file_suffix}.png")
    print("Log loss vs eDFR scatter plot created.")


def plot_legend():
    fig, ax = plt.subplots(figsize=(2.5, 0.5))
    ax.axis("off")
    ax.legend(handles=_model_legend_handles(), loc="center", ncol=len(models),
              frameon=False, fontsize=7, handlelength=1.5, columnspacing=0.8)
    plt.tight_layout(pad=0.1)
    save_fig(fig, f"legend_{file_suffix}.png")
    print("Legend plot created.")


def plot_pis_dir():
    """2-row x 4-col panel: PIW (top) and DIR (bottom) vs. true risk."""
    tau = tau_default

    def _bin_mid(s):
        lo, hi = s.strip("[]()").replace(" ", "").split(",")
        return (float(lo) + float(hi)) / 2.0

    def _load_binned(dgp, rate):
        fname = data_dir(
            f"{dgp}instability_binned_{args.condition}_n{training_sample_size}"
            f"_alpha0.05_bw0.1_true_rate{rate}.csv"
        )
        alt = results_dir(
            dgp,
            f"{dgp}instability_binned_{args.condition}_n{training_sample_size}"
            f"_alpha0.05_bw0.1_true_rate{rate}.csv"
        )
        for path in (fname, alt):
            if os.path.exists(path) and os.path.getsize(path) > 0:
                df = pd.read_csv(path)
                df["x"] = df["Bin"].apply(_bin_mid)
                return df
        return None

    col_specs = [("isotropic", 0.5), ("isotropic", 0.2),
                 ("nonlinear", 0.5), ("nonlinear", 0.2)]

    fig, axes = plt.subplots(2, 4, figsize=(9, 4.0), sharex=True)
    model_keys   = [ck  for _, ck, _ in models]
    model_labels = [lbl for _, _,  lbl in models]

    for col_idx, (dgp, rate) in enumerate(col_specs):
        binned  = _load_binned(dgp, rate)
        col_tau = rate
        col_title = (f"{dgp}\n" + r"$n_\mathrm{train}$" +
                     f" = {training_sample_size}" + r"  |  $\rho$ = " + str(rate))

        for row_idx, (metric, ylabel, ylim) in enumerate([
            ("mean_ePIW", "PIW", (0.0, 0.80)),
            ("mean_eDFR", "DIR", (0.0, 0.55)),
        ]):
            ax = axes[row_idx, col_idx]
            ax.axvline(col_tau, color="gray", linewidth=0.8, linestyle="--", alpha=0.6, zorder=1)

            if binned is None:
                ax.text(0.5, 0.5, "data unavailable", ha="center", va="center",
                        fontsize=7, transform=ax.transAxes, color="gray", style="italic")
            else:
                for ck, lbl in zip(model_keys, model_labels):
                    sub = binned[binned["Model"] == lbl].sort_values("x")
                    if sub.empty:
                        continue
                    ax.plot(sub["x"].values, sub[metric].values, color=COLORS[ck],
                            linewidth=1.1, label=lbl, zorder=3)

            ax.set_xlim(0, 1); ax.set_ylim(*ylim)
            ax.grid(linestyle="--", alpha=0.35, linewidth=0.5)
            ax.tick_params(axis="both", which="major", labelsize=6.5, length=2.5, width=0.7)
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

    fig.legend(handles=[Line2D([0], [0], color=COLORS[ck], linewidth=1.5, label=lbl)
                        for ck, lbl in zip(model_keys, model_labels)],
               loc="lower center", ncol=len(model_keys), fontsize=7, frameon=False,
               handlelength=1.6, columnspacing=0.9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, fontsize=9, y=1.01, fontweight="normal")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    save_fig(fig, f"PIS_DIR_{file_suffix}.png")
    print("PIW + DIR panel created.")


def plot_piw_dir_bar():
    """Side-by-side bar plot: average PIW (left axis) and DIR (right axis) per model."""
    labels, colors, piw_means, dir_means = [], [], [], []
    for df, ck, label in models:
        labels.append(label); colors.append(COLORS[ck])
        piw_means.append(PIW(df.T).values.mean())
        dir_means.append(_compute_edfr(df, tau_default).mean())

    x, bar_w = np.arange(len(labels)), 0.35
    fig, ax1 = plt.subplots(figsize=(2.5, 2.5))
    ax2 = ax1.twinx()

    for i, (color, pm, dm) in enumerate(zip(colors, piw_means, dir_means)):
        ax1.bar(x[i] - bar_w / 2, pm, width=bar_w, color=color, alpha=0.85, zorder=3)
        ax2.bar(x[i] + bar_w / 2, dm, width=bar_w, color=color, alpha=0.45, hatch="///", zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
    ax1.set_ylabel("Average PIW", fontsize=7)
    ax2.set_ylabel(f"Average DIR  (τ = {tau_default})", fontsize=7)
    ax1.set_ylim(0, 0.5); ax2.set_ylim(0, 0.5)
    ax1.set_title(suptitle_base, fontsize=7, pad=7)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax1.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    ax2.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    for spine in ax1.spines.values():
        spine.set_linewidth(0.5)
    plt.tight_layout(pad=0.2)
    save_fig(fig, f"piw_dir_bar_{file_suffix}.png")
    print("PIW vs DIR bar plot created.")


def plot_piw_dir_stacked():
    """Stacked plot: PIW (top) and DIR (bottom) vs true risk."""
    keys     = [ck for _, ck, _ in models]
    df_piw   = pd.DataFrame({"true_risk": true_risk.values,
                              **{ck: PIW(df.T).values for df, ck, _ in models}})
    df_edfr  = pd.DataFrame({"true_risk": true_risk.values,
                              **{ck: _compute_edfr(df, tau_default) for df, ck, _ in models}})
    db_piw  = _bin_by_risk(df_piw,  keys, bin_size=0.1)
    db_edfr = _bin_by_risk(df_edfr, keys, bin_size=0.1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(1.75, 3.2), sharex=True)
    for df, ck, label in models:
        ax1.plot(db_piw.index,  db_piw[ck],  color=COLORS[ck], linewidth=1.5, alpha=0.75, zorder=3)
        ax2.plot(db_edfr.index, db_edfr[ck], color=COLORS[ck], linewidth=1.5, zorder=3, label=label)

    ax2.axvline(tau_default, color="gray", linewidth=1, linestyle="--", alpha=0.7, zorder=2)
    ax1.set_ylim(-0.01, 0.8)
    ax2.set_xlabel("True Risk", fontsize=7)
    ax2.set_ylim(-0.01, 0.55)
    ax2.set_xlim(0, 1)
    for ax in (ax1, ax2):
        ax.grid(linestyle="--", alpha=0.4)
        ax.tick_params(axis="y", labelleft=False)
        _style_ax(ax)
    fig.suptitle(suptitle_base, fontsize=7)
    plt.tight_layout(pad=0.2)
    save_fig(fig, f"PIW_DIR_stacked_{file_suffix}.png")
    print("Stacked PIW + DIR plot created.")


def plot_pi_lens():
    """Lens plot: empirical prediction intervals for one model, sorted by mean predicted risk."""
    model_to_plot = "nn_small"
    alpha         = 0.05
    n_display     = 100
    tau           = tau_default

    focus_key   = MODEL_KEY_MAP[model_to_plot]
    focus_match = [(df, ck, lbl) for df, ck, lbl in models if ck == focus_key]
    if not focus_match:
        raise ValueError(f"plot_pi_lens: '{model_to_plot}' not found. "
                         f"Available: {[ck for _, ck, _ in models]}")
    df, ck, _ = focus_match[0]

    preds     = df.values
    mean_pred = preds.mean(axis=1)
    lo        = np.quantile(preds, alpha / 2,     axis=1)
    hi        = np.quantile(preds, 1 - alpha / 2, axis=1)
    order     = np.argsort(mean_pred)
    x_vals, lo_vals, hi_vals = mean_pred[order], lo[order], hi[order]

    if n_display is not None and n_display < len(order):
        idx    = np.round(np.linspace(0, len(order) - 1, n_display)).astype(int)
        x_vals, lo_vals, hi_vals = x_vals[idx], lo_vals[idx], hi_vals[idx]

    fig, ax = plt.subplots(figsize=(7.5, 1.75))
    ax.errorbar(x_vals, x_vals, yerr=[x_vals - lo_vals, hi_vals - x_vals],
                fmt="none", ecolor="black", elinewidth=0.6, alpha=0.8, zorder=2)
    ax.scatter(x_vals, x_vals, s=4, color="black", zorder=3, linewidths=0, label="mean prediction")
    ax.axhline(tau, color="black", linewidth=0.9, linestyle=":", alpha=0.85, zorder=4, label="threshold")
    ax.axhspan(tau, 1.05, color="darkgrey", alpha=0.2, zorder=1, label="treat zone")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("True risk", fontsize=7)
    ax.set_ylabel("Predicted risk across runs", fontsize=7)
    ax.tick_params(axis="both", which="major", labelsize=6.5, length=2.5, width=0.7)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    ax.legend(fontsize=6, loc="lower right", frameon=True)
    save_fig(fig, f"pi_lens_{model_to_plot}_{file_suffix}.png")
    print("Prediction interval lens plot created.")


def plot_piw_edfr_diff_stacked():
    """Stacked plot: Resampled - Fixed difference in ePIW (top) and eDFR (bottom) vs true risk."""
    data_R = _load_condition_tag("R")
    data_F = _load_condition_tag("F")

    common_keys   = set(data_R) & set(data_F)
    active_models = [(df, ck, lbl) for df, ck, lbl in models if ck in common_keys]

    if not active_models:
        print("WARNING: No models found in both conditions — skipping diff plot.")
        return

    df_piw  = pd.DataFrame({"true_risk": true_risk.values})
    df_edfr = pd.DataFrame({"true_risk": true_risk.values})
    for _, ck, _ in active_models:
        df_piw[ck]  = PIW(data_R[ck].T).values - PIW(data_F[ck].T).values
        df_edfr[ck] = _compute_edfr(data_R[ck], tau_default) - _compute_edfr(data_F[ck], tau_default)

    active_keys = [ck for _, ck, _ in active_models]
    db_piw  = _bin_by_risk(df_piw,  active_keys, bin_size=0.1)
    db_edfr = _bin_by_risk(df_edfr, active_keys, bin_size=0.1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(1.75, 3.2), sharex=True)
    for _, ck, lbl in active_models:
        ax1.plot(db_piw.index,  db_piw[ck],  color=COLORS[ck], linewidth=1.5, alpha=0.75, zorder=3)
        ax2.plot(db_edfr.index, db_edfr[ck], color=COLORS[ck], linewidth=1.5, zorder=3, label=lbl)

    ax2.axvline(tau_default, color="gray", linewidth=1, linestyle="--", alpha=0.7, zorder=2)
    for ax in (ax1, ax2):
        ax.axhline(0, color="black", linewidth=0.7, linestyle="-", alpha=0.5, zorder=2)
        ax.grid(linestyle="--", alpha=0.4)
        ax.tick_params(axis="y", labelleft=False)
        _style_ax(ax)
    ax2.set_xlabel("True Risk", fontsize=7)
    ax2.set_xlim(0, 1)
    fig.suptitle(f"{data_type_chosen}\n$n_{{train}}$ = {training_sample_size}{rate_label}\n"
                 r"$\Delta$ = Resampled $-$ Fixed", fontsize=7)
    plt.tight_layout(pad=0.2)
    save_fig(fig, f"PIW_eDFR_diff_stacked_{file_suffix}.png")
    print("Diff stacked ePIW + eDFR plot created.")


def plot_piw_edfr_bar_by_condition():
    """Grouped bar plot: ePIW (solid) and eDFR (hatched) per model, grouped by condition."""
    data_R = _load_condition_tag("R")
    data_F = _load_condition_tag("F")

    common_keys   = set(data_R) & set(data_F)
    active_models = [(df, ck, lbl) for df, ck, lbl in models if ck in common_keys]

    if not active_models:
        print("WARNING: No models found in both conditions — skipping.")
        return

    conditions  = [("Resampled", data_R), ("Fixed", data_F)]
    n_cond      = len(conditions)
    n_mods      = len(active_models)
    bar_w, pair_gap, model_gap, group_gap = 0.08, 0.02, 0.05, 0.6
    pair_width  = bar_w * 2 + pair_gap
    model_step  = pair_width + model_gap
    group_width = n_mods * model_step
    group_centers = [0, group_width + group_gap]

    x_positions = {
        (ci, mi): (group_centers[ci] + mi * model_step,
                   group_centers[ci] + mi * model_step + bar_w + pair_gap)
        for ci in range(n_cond) for mi in range(n_mods)
    }

    fig, ax1 = plt.subplots(figsize=(3.5, 2.5))
    ax2 = ax1.twinx()

    for ci, (_, data_dict) in enumerate(conditions):
        for mi, (_, ck, _) in enumerate(active_models):
            color    = COLORS[ck]
            df_mat   = data_dict[ck]
            x_piw, x_edfr = x_positions[(ci, mi)]
            ax1.bar(x_piw,  PIW(df_mat.T).values.mean(), width=bar_w, color=color, alpha=0.85, zorder=3)
            ax2.bar(x_edfr, _compute_edfr(df_mat, tau_default).mean(), width=bar_w,
                    color=color, alpha=0.45, hatch="///", zorder=3)

    mid_x = (group_centers[0] + group_width + group_centers[1]) / 2
    cond_tick_x = [group_centers[ci] + (group_width - model_step) / 2 for ci in range(n_cond)]
    ax1.set_xticks(cond_tick_x)
    ax1.set_xticklabels(["Resampled", "Fixed"], fontsize=7)
    ax1.set_ylabel("Average ePIW", fontsize=7)
    ax2.set_ylabel(f"Average eDFR  (τ = {tau_default})", fontsize=7)
    ax1.set_ylim(0, 0.5); ax2.set_ylim(0, 0.5)
    ax1.set_xlim(group_centers[0] - model_step * 0.5,
                 group_centers[1] + group_width - model_step * 0.5)
    ax1.set_title(suptitle_base, fontsize=7, pad=7)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax1.axvline(mid_x, color="gray", linewidth=0.6, linestyle="--", alpha=0.5, zorder=1)
    ax1.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    ax2.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.8)
    for spine in ax1.spines.values():
        spine.set_linewidth(0.5)
    plt.tight_layout(pad=0.2)
    save_fig(fig, f"piw_edfr_bar_by_condition_{file_suffix}.png")
    print("Condition-grouped ePIW/eDFR bar plot created.")


def plot_individual_instability_portrait():
    """
    Two-panel strip chart for the most-unstable individual across RF-L and NN-S
    under fixed training data (nonlinear DGP, n=5000).
    """
    TAU     = 0.50
    N_FIXED = 5000
    RATE    = 0.5

    rf_path = results_dir("nonlinear", "RandomForest", f"n{N_FIXED}",
                          f"F_risk_mf{args.m}_mln1000_ne500_rate{RATE}.csv")
    nn_path = results_dir("nonlinear", "OneLayerNN", f"n{N_FIXED}",
                          f"F_risk_SGD_h7_rate{RATE}.csv")

    df_rf = _load(rf_path)
    df_nn = _load(nn_path)
    if df_rf is None or df_nn is None:
        print("WARNING: portrait — missing RF-L or NN-S file, skipping.", flush=True)
        return

    mat_rf = df_rf.values if df_rf.shape[1] > df_rf.shape[0] else df_rf.T.values
    mat_nn = df_nn.values if df_nn.shape[1] > df_nn.shape[0] else df_nn.T.values

    idx     = int(np.argmax((mat_rf.max(axis=1) - mat_rf.min(axis=1)) +
                             (mat_nn.max(axis=1) - mat_nn.min(axis=1))))
    B       = mat_rf.shape[1]
    x       = np.arange(1, B + 1)

    treat_color   = "#2E7D32"
    notreat_color = "#C62828"
    rf_color      = "#8B4513"
    nn_color      = "#1F6AA5"

    def _stats(runs):
        n_treat = (runs >= TAU).sum()
        return runs.max() - runs.min(), n_treat, B - n_treat, min(n_treat, B - n_treat)

    panel_configs = [
        ("RF-L", mat_rf[idx], rf_color, *_stats(mat_rf[idx])),
        ("NN-S", mat_nn[idx], nn_color, *_stats(mat_nn[idx])),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True, constrained_layout=True)
    for ax, (label, runs, mcolor, rr, nt, nnt, dis) in zip(axes, panel_configs):
        for xi, yi in zip(x, runs):
            ax.scatter(xi, yi, color=treat_color if yi >= TAU else notreat_color,
                       s=14, zorder=4, linewidths=0)
        ax.plot(x, runs, color=mcolor, linewidth=0.6, alpha=0.45, zorder=3)
        ax.axhline(TAU, color="black", linewidth=0.9, linestyle="--", alpha=0.7, zorder=2)
        ax.axhspan(TAU, 1.0, color=treat_color,   alpha=0.04, zorder=1)
        ax.axhspan(0.0, TAU, color=notreat_color,  alpha=0.04, zorder=1)
        ax.set_ylabel("Predicted risk", fontsize=7)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
        ax.tick_params(axis="both", labelsize=6, length=2, width=0.5)
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
        ax.text(0.01, 0.93, label, transform=ax.transAxes,
                fontsize=7, fontweight="bold", color=mcolor, va="top", ha="left")
        ax.text(B + 1, TAU, r"$\tau = 0.50$",
                va="center", ha="left", fontsize=5.5, color="black", alpha=0.8)
        ax.text(1.01, 0.5,
                f"Risk range:  {rr:.3f}\nTreat:       {nt}/{B}\n"
                f"No treat:    {nnt}/{B}\nDisagreement: {dis}/{B}",
                transform=ax.transAxes, fontsize=5.5, va="center", ha="left",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="lightgray", linewidth=0.5))

    axes[-1].set_xlabel("Pipeline instantiation", fontsize=7)
    axes[0].legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=treat_color,
               markersize=5, label="Treatment"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=notreat_color,
               markersize=5, label="No treatment"),
    ], fontsize=6, loc="upper right", framealpha=0.7, edgecolor="lightgray", borderpad=0.4)
    fig.suptitle("Prediction instability for the most unstable individual — "
                 "RF-L vs NN-S, Fixed training data, nonlinear DGP, $n = 5{,}000$", fontsize=7)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out_path = os.path.join(PLOTS_DIR, "individual_instability_portrait_nonlinear_n5000.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved: {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
plot_map = {
    "variance":                       plot_variance,
    "mse":                            plot_mse,
    "logloss":                        plot_logloss,
    "logloss_overall":                plot_logloss_overall,
    "epiw":                           plot_epiw,
    "epiw_bar":                       plot_epiw_bar,
    "logloss_epiw_combined":          plot_logloss_epiw_combined,
    "logloss_epiw_scatter":           plot_logloss_epiw_scatter,
    "logloss_vs_mse":                 plot_logloss_vs_mse,
    "logloss_vs_bias":                plot_logloss_vs_bias,
    "logloss_vs_variance":            plot_logloss_vs_variance,
    "logloss_vs_edfr":                plot_logloss_vs_edfr,
    "edfr":                           plot_edfr,
    "edfr_bar":                       plot_edfr_bar,
    "auc":                            plot_auc,
    "legend":                         plot_legend,
    "pis_dir":                        plot_pis_dir,
    "piw_dir_bar":                    plot_piw_dir_bar,
    "piw_dir_stacked":                plot_piw_dir_stacked,
    "pi_lens":                        plot_pi_lens,
    "piw_edfr_diff_stacked":          plot_piw_edfr_diff_stacked,
    "piw_edfr_bar_by_condition":      plot_piw_edfr_bar_by_condition,
    "individual_instability_portrait":plot_individual_instability_portrait,
}

for name, fn in plot_map.items():
    if run_all or name in plots_requested:
        print(f"\n--- Generating: {name} ---", flush=True)
        fn()

print(f"\nJob completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)