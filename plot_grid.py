import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
from datetime import datetime
from config import COLORS, set_plot_style
from src import PIW
from paths import results_dir, data_dir, plots_dir

print(f"Job started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

set_plot_style()

PLOTS_DIR = plots_dir("summary")
M         = 0.3   # max_features for RF

# ------------------------------------------------------------------
# Grid definition
#   rows:    data_type
#   cols:    (rate, n)
# ------------------------------------------------------------------
ROWS = ["isotropic", "nonlinear"]
COLS = [
    (0.5, 500),
    (0.5, 5000),
    (0.2, 500),
    (0.2, 5000),
]
COL_TITLES = [
    r"$\rho=0.5$, $n=500$",
    r"$\rho=0.5$, $n=5000$",
    r"$\rho=0.2$, $n=500$",
    r"$\rho=0.2$, $n=5000$",
]
ROW_TITLES = ["Isotropic", "Nonlinear"]

TAU_MAP = {0.5: 0.5, 0.2: 0.2}   # eDFR threshold mirrors target_rate

# Model registry — (internal_key, display_label)
MODEL_REGISTRY = [
    ("logistic_lbfgs",      "Log-LBFGS"),
    ("logistic_sgd",        "Log-SGD"),
    ("random_forest_small", "RF-S"),
    ("random_forest_large", "RF-L"),
    ("one_layer_small",     "NN-S"),
    ("one_layer_large",     "NN-L"),
]

# ------------------------------------------------------------------
# Shared hyperparameter configs (used by logloss-vs-epiw plots)
# ------------------------------------------------------------------
RF_CONFIGS = [
    (0.8, "mf=0.8"),
    (0.5, "mf=0.5"),
    (0.3, "mf=0.3"),
    (0.1, "mf=0.1"),
]
WD_CONFIGS = [
    (0.0001, "wd=0.0001"),
    (0.001,  "wd=0.001"),
    (0.01,   "wd=0.01"),
    (0.1,    "wd=0.1"),
]
LOGISTIC_CONFIGS = [
    ("logistic_lbfgs", "Log-LBFGS", "^", COLORS["logistic_lbfgs"]),
    ("logistic_sgd",   "Log-SGD",   "^", COLORS["logistic_sgd"]),
]
RF_COLORS = {
    0.8: "#3B1005",
    0.5: "#8B4513",
    0.3: "#CD853F",
    0.1: "#F5CBA7",
}
WD_COLORS = {
    0.0001: "#0A1F3A",
    0.001:  "#1A5A8A",
    0.01:   "#3D7FA8",
    0.1:    "#7BB8D4",
}

# ------------------------------------------------------------------
# I/O helpers
# ------------------------------------------------------------------
def _load(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None


def _load_condition(data_type, n, rate, tag_str):
    rate_tag = f"_rate{rate}"

    def rf_path(mln):
        return results_dir(
            data_type, "RandomForest", f"n{n}",
            f"{tag_str}_risk_mf{M}_mln{mln}_ne500{rate_tag}.csv"
        )

    raw = [
        (_load(results_dir(data_type, "Logistic",    f"n{n}", f"{tag_str}_risk_LBFGS{rate_tag}.csv")),      "logistic_lbfgs"),
        (_load(results_dir(data_type, "Logistic",    f"n{n}", f"{tag_str}_risk_SGD{rate_tag}.csv")),        "logistic_sgd"),
        (_load(rf_path(10)),                                                                                  "random_forest_small"),
        (_load(rf_path(1000)),                                                                                "random_forest_large"),
        (_load(results_dir(data_type, "OneLayerNN",  f"n{n}", f"{tag_str}_risk_SGD_h7{rate_tag}.csv")),     "one_layer_small"),
        (_load(results_dir(data_type, "OneLayerNN",  f"n{n}", f"{tag_str}_risk_SGD_h100{rate_tag}.csv")),   "one_layer_large"),
    ]
    return {
        ck: df.T          # (n_pop, B) as DataFrame
        for df, ck in raw
        if df is not None
    }


def _load_population(data_type, rate):
    rate_tag = f"_rate{rate}"
    return pd.read_csv(data_dir("DGP", data_type, f"population{rate_tag}.csv"))


def _compute_edfr(mat, tau):
    """mat: (n_pop, B) ndarray. Returns (n_pop,) eDFR."""
    p_pos = (mat >= tau).astype(float).mean(axis=1)
    return 2 * p_pos * (1 - p_pos)


def _compute_logloss_from_risk(risk_mat, pop, rate):
    """Fall back to computing log loss from risk when bp file is missing."""
    y = pop["Y"].values
    p = np.clip(risk_mat, 1e-7, 1 - 1e-7)
    return -(y[:, None] * np.log(p) + (1 - y[:, None]) * np.log(1 - p))


def _orient(mat, n_individuals):
    """Ensure mat is (n_individuals, B)."""
    return mat.T if mat.shape[0] != n_individuals else mat


# ------------------------------------------------------------------
# Shared point loaders for logloss-vs-epiw scatter plots
# ------------------------------------------------------------------
def _get_point(model_type, tag, rate, hp_val, true_risk, n_fixed):
    """Load risk/bp for RF or NN at a given hyperparameter value."""
    rate_tag = f"_rate{rate}"
    if model_type == "rf":
        risk_path = results_dir("nonlinear", "RandomForest", f"n{n_fixed}",
                                f"{tag}_risk_mf{hp_val}_mln10_ne500{rate_tag}.csv")
        bp_path   = results_dir("nonlinear", "RandomForest", f"n{n_fixed}",
                                f"{tag}_bp_mf{hp_val}_mln10_ne500{rate_tag}.csv")
        if not os.path.exists(risk_path):
            risk_path = results_dir("nonlinear", "RandomForest", f"n{n_fixed}",
                                    f"{tag}_wd__risk_mf{hp_val}_mln10_ne500{rate_tag}.csv")
            bp_path   = results_dir("nonlinear", "RandomForest", f"n{n_fixed}",
                                    f"{tag}_wd__bp_mf{hp_val}_mln10_ne500{rate_tag}.csv")
    else:
        wd_infix  = "" if hp_val == 0 else f"wd{hp_val}_"
        risk_path = results_dir("nonlinear", "OneLayerNN", f"n{n_fixed}",
                                f"{tag}_wd__{wd_infix}risk_SGD_h500{rate_tag}.csv")
        bp_path   = results_dir("nonlinear", "OneLayerNN", f"n{n_fixed}",
                                f"{tag}_wd__{wd_infix}bp_SGD_h500{rate_tag}.csv")

    df_risk = _load(risk_path)
    if df_risk is None:
        print(f"WARNING: Missing risk — {model_type}, {tag}, rate={rate}, hp={hp_val}", flush=True)
        return None

    risk_mat = _orient(df_risk.values, len(true_risk))

    df_bp = _load(bp_path)
    if df_bp is None:
        print(f"INFO: bp missing for {model_type} hp={hp_val}, computing from risk.", flush=True)
        bp_mat = _compute_logloss_from_risk(risk_mat, _load_population("nonlinear", rate), rate)
    else:
        bp_mat = _orient(df_bp.values, len(true_risk))

    return _summarise_point(risk_mat, bp_mat)


def _get_logistic_point(ck, tag, rate, true_risk, n_fixed):
    """Load risk/bp for a logistic model."""
    solver    = "LBFGS" if ck == "logistic_lbfgs" else "SGD"
    rate_tag  = f"_rate{rate}"
    risk_path = results_dir("nonlinear", "Logistic", f"n{n_fixed}",
                            f"{tag}_risk_{solver}{rate_tag}.csv")
    bp_path   = results_dir("nonlinear", "Logistic", f"n{n_fixed}",
                            f"{tag}_bp_{solver}{rate_tag}.csv")

    df_risk = _load(risk_path)
    if df_risk is None:
        print(f"WARNING: Missing risk — {ck}, {tag}, rate={rate}", flush=True)
        return None

    risk_mat = _orient(df_risk.values, len(true_risk))

    df_bp = _load(bp_path)
    if df_bp is None:
        print(f"INFO: bp missing for {ck}, computing from risk.", flush=True)
        bp_mat = _compute_logloss_from_risk(risk_mat, _load_population("nonlinear", rate), rate)
    else:
        bp_mat = _orient(df_bp.values, len(true_risk))

    return _summarise_point(risk_mat, bp_mat)


def _summarise_point(risk_mat, bp_mat):
    """Return (ll_mean, ll_sd, epiw_mean) for a single model/config point."""
    ll_per_run = bp_mat.mean(axis=0)        # (B,)
    ll_m, ll_s = ll_per_run.mean(), ll_per_run.std()
    epiw_m     = PIW(pd.DataFrame(risk_mat.T)).values.mean()
    return ll_m, ll_s, epiw_m


def _draw_logloss_epiw_panels(axes, cols, col_titles, n_fixed, xlim=None):
    """
    Shared drawing logic for logloss-vs-epiw scatter plots.
    axes     : flat array of Axes, one per column
    cols     : list of (tag, rate) tuples
    n_fixed  : training sample size
    xlim     : optional (xmin, xmax) tuple
    """
    for ci, (tag, rate) in enumerate(cols):
        ax        = axes[ci]
        pop       = _load_population("nonlinear", rate)
        true_risk = pop["p"].values

        for hp_val, lbl in RF_CONFIGS:
            result = _get_point("rf", tag, rate, hp_val, true_risk, n_fixed)
            if result is None:
                continue
            ll_m, ll_s, epiw_m = result
            ax.errorbar(ll_m, epiw_m, xerr=ll_s, fmt="o", color=RF_COLORS[hp_val],
                        markersize=4, capsize=2, capthick=0.8, linewidth=0.8, zorder=3, alpha=0.9)

        for hp_val, lbl in WD_CONFIGS:
            result = _get_point("nn", tag, rate, hp_val, true_risk, n_fixed)
            if result is None:
                continue
            ll_m, ll_s, epiw_m = result
            ax.errorbar(ll_m, epiw_m, xerr=ll_s, fmt="D", color=WD_COLORS[hp_val],
                        markersize=4, capsize=2, capthick=0.8, linewidth=0.8, zorder=3, alpha=0.9)

        for ck, lbl, marker, color in LOGISTIC_CONFIGS:
            result = _get_logistic_point(ck, tag, rate, true_risk, n_fixed)
            if result is None:
                continue
            ll_m, ll_s, epiw_m = result
            ax.errorbar(ll_m, epiw_m, xerr=ll_s, fmt=marker, color=color,
                        markersize=4, capsize=2, capthick=0.8, linewidth=0.8, zorder=3, alpha=0.9)

        ax.set_title(col_titles[ci], fontsize=7, pad=4)
        ax.set_xlabel("Mean Log Loss", fontsize=6)
        if xlim:
            ax.set_xlim(*xlim)
        ax.grid(linestyle="--", alpha=0.35)
        ax.tick_params(axis="both", labelsize=6, length=2, width=0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)

    y_max = max(ax.get_ylim()[1] for ax in axes)
    for ci, ax in enumerate(axes):
        ax.set_ylim(-0.01, y_max)
        if ci == 0:
            ax.set_ylabel(r"$\overline{\mathrm{ePIW}}$", fontsize=7)
            ax.tick_params(axis="y", labelsize=6, length=2, width=0.5)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

    logistic_handles = [mpatches.Patch(facecolor=COLORS[ck], label=lbl)
                        for ck, lbl, _, _ in LOGISTIC_CONFIGS]
    rf_handles       = [mpatches.Patch(facecolor=RF_COLORS[mf], label=f"RF {lbl}")
                        for mf, lbl in RF_CONFIGS]
    nn_handles       = [mpatches.Patch(facecolor=WD_COLORS[wd], label=f"NN {lbl}")
                        for wd, lbl in WD_CONFIGS]
    return logistic_handles + rf_handles + nn_handles


# ------------------------------------------------------------------
# Bar layout constants
# ------------------------------------------------------------------
BAR_W     = 0.08
PAIR_GAP  = 0.02
MODEL_GAP = 0.05
GROUP_GAP = 0.30

pair_width  = BAR_W * 2 + PAIR_GAP
model_step  = pair_width + MODEL_GAP
n_models    = len(MODEL_REGISTRY)
group_width = n_models * model_step

group_centers = [0, group_width + GROUP_GAP]

def _x_positions():
    """Return dict (cond_idx, model_idx) -> (x_piw, x_edfr)."""
    pos = {}
    for ci in range(2):
        for mi in range(n_models):
            base = group_centers[ci] + mi * model_step
            pos[(ci, mi)] = (base, base + BAR_W + PAIR_GAP)
    return pos

X_POS  = _x_positions()
MID_X  = (group_centers[0] + group_width + group_centers[1]) / 2
XLIM   = (
    group_centers[0] - model_step * 0.5,
    group_centers[1] + group_width - model_step * 0.5,
)
XTICKS = [
    group_centers[ci] + (group_width - model_step) / 2
    for ci in range(2)
]


# ------------------------------------------------------------------
# Draw one panel into a given ax
# ------------------------------------------------------------------
def _draw_panel(ax1, data_type, n, rate):
    tau = TAU_MAP[rate]

    data_R = _load_condition(data_type, n, rate, "R")
    data_F = _load_condition(data_type, n, rate, "F")

    common_keys   = set(data_R) & set(data_F)
    active_models = [(ck, lbl) for ck, lbl in MODEL_REGISTRY if ck in common_keys]

    if not active_models:
        ax1.text(0.5, 0.5, "No data", transform=ax1.transAxes,
                 ha="center", va="center", fontsize=6)
        return

    for ci, data_dict in enumerate([data_R, data_F]):
        for mi, (ck, _) in enumerate(active_models):
            mat   = data_dict[ck]
            color = COLORS[ck]

            piw_mean  = PIW(mat.T).values.mean()
            edfr_mean = _compute_edfr(mat.values, tau).mean()

            x_piw, x_edfr = X_POS[(ci, mi)]

            ax1.bar(x_piw,  piw_mean,  width=BAR_W, color=color, alpha=0.85, zorder=3)
            ax1.bar(x_edfr, edfr_mean, width=BAR_W, color=color, alpha=0.45,
                    hatch="///", zorder=3)

    ax1.set_xticks(XTICKS)
    ax1.set_xticklabels(["Resampled", "Fixed"], fontsize=6)
    ax1.set_xlim(*XLIM)
    ax1.axvline(MID_X, color="gray", linewidth=0.6, linestyle="--", alpha=0.5, zorder=1)
    ax1.set_ylim(0, 0.7)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax1.tick_params(axis="both", labelsize=6, length=2, width=0.6)
    for spine in ax1.spines.values():
        spine.set_linewidth(0.4)


# ------------------------------------------------------------------
# Plot functions
# ------------------------------------------------------------------
def plot_stacked_nonlinear_resampled_vs_fixed_5000():
    """
    2-row x 4-col grid of stacked line plots — nonlinear DGP only.
    Rows:    ePIW (top) / eDFR (bottom)
    Cols:    Resampled rho=0.5 | Resampled rho=0.2 | Fixed rho=0.5 | Fixed rho=0.2
    x-axis:  true risk (binned); n fixed at 5000
    """
    N_FIXED = 5000

    COLS_STACK = [("R", 0.5), ("R", 0.2), ("F", 0.5), ("F", 0.2)]
    COL_TITLES_STACK = [
        r"Resampled  $\rho=0.5$",
        r"Resampled  $\rho=0.2$",
        r"Fixed  $\rho=0.5$",
        r"Fixed  $\rho=0.2$",
    ]
    ROW_TITLES_STACK = ["ePIW", "eDFR"]

    fig, axes = plt.subplots(2, 4, figsize=(7.5, 2.2), sharex=True, constrained_layout=True)

    for ci, (tag, rate) in enumerate(COLS_STACK):
        tau     = TAU_MAP[rate]
        ax_piw  = axes[0, ci]
        ax_edfr = axes[1, ci]

        data = _load_condition("nonlinear", N_FIXED, rate, tag)
        if not data:
            ax_piw.text(0.5, 0.5, "No data", transform=ax_piw.transAxes,
                        ha="center", va="center", fontsize=6)
            continue

        pop       = _load_population("nonlinear", rate)
        true_risk = pop["p"].values

        for ck, lbl in MODEL_REGISTRY:
            if ck not in data:
                continue

            mat  = data[ck]
            epiw = PIW(mat.T).values
            edfr = _compute_edfr(mat.values, tau)

            df_tmp = pd.DataFrame({"true_risk": true_risk, "epiw": epiw, "edfr": edfr})
            df_tmp["risk_bin"] = (df_tmp["true_risk"] // 0.15 * 0.15).round(2)
            binned = df_tmp.groupby("risk_bin")[["epiw", "edfr"]].mean()

            color = COLORS[ck]
            ax_piw.plot(binned.index, binned["epiw"], color=color, linewidth=1.2, alpha=0.8, zorder=3)
            ax_edfr.plot(binned.index, binned["edfr"], color=color, linewidth=1.2, alpha=0.8,
                         zorder=3, label=lbl)

        ax_piw.axhline(0,    color="black", linewidth=0.6, linestyle="-",  alpha=0.4, zorder=2)
        ax_edfr.axhline(0,   color="black", linewidth=0.6, linestyle="-",  alpha=0.4, zorder=2)
        ax_edfr.axvline(tau, color="gray",  linewidth=0.8, linestyle="--", alpha=0.6, zorder=2)

        for ax in (ax_piw, ax_edfr):
            ax.grid(linestyle="--", alpha=0.35)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 0.5)
            ax.tick_params(axis="both", labelsize=6, length=2, width=0.5)
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)

    for ci, ct in enumerate(COL_TITLES_STACK):
        axes[0, ci].set_title(ct, fontsize=7, pad=1)

    fig.text(0.255, 1.01, "Resampled Training Data", ha="center", va="bottom",
             fontsize=7, fontweight="bold", transform=fig.transFigure)
    fig.text(0.755, 1.01, "Fixed Training Data", ha="center", va="bottom",
             fontsize=7, fontweight="bold", transform=fig.transFigure)

    for ri, row_title in enumerate(ROW_TITLES_STACK):
        axes[ri, 0].set_ylabel(row_title, fontsize=7)

    for ri in range(2):
        for ci in range(1, 4):
            axes[ri, ci].set_yticklabels([])
            axes[ri, ci].tick_params(axis="y", length=0)

    for ci in range(4):
        axes[1, ci].set_xlabel("True Risk", fontsize=6)

    color_handles = [mpatches.Patch(facecolor=COLORS[ck], label=lbl) for ck, lbl in MODEL_REGISTRY]
    fig.legend(handles=color_handles, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=6, fontsize=6, framealpha=0.7)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out_path = os.path.join(PLOTS_DIR, "piw_edfr_stacked_nonlinear_R_vs_F_n5000.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved: {out_path}")


def plot_rf_wd_nn_logloss_vs_epiw():
    """
    1-row x 4-col scatter: nonlinear DGP, n=5000.
    Cols: Resampled rho=0.5 | Resampled rho=0.2 | Fixed rho=0.5 | Fixed rho=0.2
    """
    N_FIXED    = 5000
    cols       = [("R", 0.5), ("R", 0.2), ("F", 0.5), ("F", 0.2)]
    col_titles = [r"Resampled  $\rho=0.5$", r"Resampled  $\rho=0.2$",
                  r"Fixed  $\rho=0.5$",     r"Fixed  $\rho=0.2$"]

    fig, axes = plt.subplots(1, 4, figsize=(7.5, 1.85), sharey=False, constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.22, wspace=0.08)

    legend_handles = _draw_logloss_epiw_panels(axes, cols, col_titles, N_FIXED)

    fig.text(0.255, 0.97, "Resampled Training Data", ha="center", va="bottom",
             fontsize=7, fontweight="bold", transform=fig.transFigure)
    fig.text(0.755, 0.97, "Fixed Training Data", ha="center", va="bottom",
             fontsize=7, fontweight="bold", transform=fig.transFigure)
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=5, fontsize=6, framealpha=0.7)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out_path = os.path.join(PLOTS_DIR, "logloss_vs_epiw_rf_wd_nn_nonlinear_n5000.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved: {out_path}", flush=True)


def plot_rf_wd_nn_logloss_vs_epiw_rho05():
    """
    1-row x 2-col scatter: nonlinear DGP, n=5000, rho=0.5 only.
    Cols: Resampled rho=0.5 | Fixed rho=0.5
    x error bars show +/- 1 SD of mean log loss across runs.
    """
    N_FIXED    = 5000
    cols       = [("R", 0.5), ("F", 0.5)]
    col_titles = [r"Resampled  $\rho=0.5$", r"Fixed  $\rho=0.5$"]

    fig, axes = plt.subplots(1, 2, figsize=(5.0, 1.75), sharey=False, constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.22, wspace=0.08)

    legend_handles = _draw_logloss_epiw_panels(axes, cols, col_titles, N_FIXED, xlim=(0.42, 0.57))

    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=5, fontsize=6, framealpha=0.7)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out_path = os.path.join(PLOTS_DIR, "logloss_vs_epiw_rf_wd_nn_nonlinear_n5000_rho05.pdf")
    fig.savefig(out_path, bbox_inches="tight", transparent=True)
    print(f"Saved: {out_path}", flush=True)


def plot_stability_vs_n():
    """
    1-row x 4-col connected dot plot: nonlinear DGP.
    Cols: Resampled rho=0.5 | Resampled rho=0.2 | Fixed rho=0.5 | Fixed rho=0.2
    x-axis: training sample size (log scale); y-axis: mean ePIW
    """
    N_SIZES    = [500, 5000, 50000]
    CONDITIONS = [
        ("R", 0.5, r"Resampled  $\rho=0.5$"),
        ("R", 0.2, r"Resampled  $\rho=0.2$"),
        ("F", 0.5, r"Fixed  $\rho=0.5$"),
        ("F", 0.2, r"Fixed  $\rho=0.2$"),
    ]

    results = {}
    for tag, rate, _ in CONDITIONS:
        tau = TAU_MAP[rate]
        for n in N_SIZES:
            data = _load_condition("nonlinear", n, rate, tag)
            if not data:
                continue
            for ck, _ in MODEL_REGISTRY:
                if ck not in data:
                    print(f"WARNING: missing — {ck}, {tag}, rate={rate}, n={n}", flush=True)
                    continue
                mat  = data[ck]
                epiw = PIW(mat.T).values
                edfr = _compute_edfr(mat.values, tau)
                results[(tag, rate, ck, n)] = (epiw.mean(), epiw.std(), edfr.mean(), edfr.std())

    fig, axes = plt.subplots(1, 4, figsize=(7.5, 1.85), sharey=False, constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.22, wspace=0.08)

    for col, (tag, rate, cond_label) in enumerate(CONDITIONS):
        ax = axes[col]
        for ck, lbl in MODEL_REGISTRY:
            color        = COLORS[ck]
            ns_available = sorted(n for (t, r, k, n) in results if t == tag and r == rate and k == ck)
            if not ns_available:
                continue
            ys = [results[(tag, rate, ck, n)][0] for n in ns_available]
            ax.plot(ns_available, ys, color=color, linewidth=1.0,
                    marker="o", markersize=3.0, label=lbl, zorder=3)

        ax.set_xscale("log")
        ax.set_xlim(400, 60000)
        ax.set_xticks(N_SIZES)
        ax.set_xticklabels([str(n) for n in N_SIZES], fontsize=5, rotation=30, ha="right")
        ax.set_ylim(bottom=0)
        ax.set_title(cond_label, fontsize=7, pad=4)
        ax.grid(linestyle="--", alpha=0.35)
        ax.tick_params(axis="both", labelsize=6, length=2, width=0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)

        if col == 0:
            ax.set_ylabel(r"$\overline{\mathrm{ePIW}}$", fontsize=7)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

    fig.text(0.255, 0.97, "Resampled Training Data", ha="center", va="bottom",
             fontsize=7, fontweight="bold", transform=fig.transFigure)
    fig.text(0.755, 0.97, "Fixed Training Data", ha="center", va="bottom",
             fontsize=7, fontweight="bold", transform=fig.transFigure)

    color_handles = [mpatches.Patch(facecolor=COLORS[ck], label=lbl) for ck, lbl in MODEL_REGISTRY]
    fig.legend(handles=color_handles, loc="lower center", bbox_to_anchor=(0.5, -0.1),
               ncol=len(MODEL_REGISTRY), fontsize=6, framealpha=0.7)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out_path = os.path.join(PLOTS_DIR, "stability_vs_n_nonlinear.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved: {out_path}", flush=True)


def plot_epiw_vs_n_rho05():
    """
    1-row x 2-col connected dot plot: nonlinear DGP, rho=0.5 only.
    Col 1: Resampled rho=0.5 | Col 2: Fixed rho=0.5
    x-axis: training sample size (log scale); y-axis: mean ePIW
    """
    N_SIZES    = [500, 5000, 50000]
    CONDITIONS = [
        ("R", 0.5, r"Resampled  $\rho=0.5$"),
        ("F", 0.5, r"Fixed  $\rho=0.5$"),
    ]

    results = {}
    for tag, rate, _ in CONDITIONS:
        tau = TAU_MAP[rate]
        for n in N_SIZES:
            data = _load_condition("nonlinear", n, rate, tag)
            if not data:
                continue
            pop    = _load_population("nonlinear", rate)
            y_true = pop["Y"].values
            for ck, _ in MODEL_REGISTRY:
                if ck not in data:
                    print(f"WARNING: missing — {ck}, {tag}, rate={rate}, n={n}", flush=True)
                    continue
                mat        = data[ck]
                epiw       = PIW(mat.T).values
                edfr       = _compute_edfr(mat.values, tau)
                p          = np.clip(mat.values, 1e-7, 1 - 1e-7)
                ll_per_run = -(y_true[:, None] * np.log(p) + (1 - y_true[:, None]) * np.log(1 - p)).mean(axis=0)
                results[(tag, rate, ck, n)] = (epiw.mean(), edfr.mean(), ll_per_run.mean())

    fig, axes = plt.subplots(1, 2, figsize=(5.0, 1.5), sharey=False, constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.22, wspace=0.08)

    for ci, (tag, rate, cond_label) in enumerate(CONDITIONS):
        ax = axes[ci]
        for ck, lbl in MODEL_REGISTRY:
            color        = COLORS[ck]
            ns_available = sorted(n for (t, r, k, n) in results if t == tag and r == rate and k == ck)
            if not ns_available:
                continue
            ys = [results[(tag, rate, ck, n)][0] for n in ns_available]
            ax.plot(ns_available, ys, color=color, linewidth=1.0,
                    marker="o", markersize=3.0, label=lbl, zorder=3)

        ax.set_xscale("log")
        ax.set_xlim(400, 60000)
        ax.set_xticks(N_SIZES)
        ax.set_xticklabels([str(n) for n in N_SIZES], fontsize=5, rotation=30, ha="right")
        ax.set_ylim(bottom=-0.01)
        ax.set_title(cond_label, fontsize=7, pad=4)
        ax.grid(linestyle="--", alpha=0.35)
        ax.tick_params(axis="both", labelsize=6, length=2, width=0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
        if ci == 0:
            ax.set_ylabel(r"$\overline{\mathrm{ePIW}}$", fontsize=7)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

    color_handles = [mpatches.Patch(facecolor=COLORS[ck], label=lbl) for ck, lbl in MODEL_REGISTRY]
    fig.legend(handles=color_handles, loc="lower center", bbox_to_anchor=(0.5, -0.1),
               ncol=len(MODEL_REGISTRY), fontsize=6, framealpha=0.7)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out_path = os.path.join(PLOTS_DIR, "epiw_vs_n_nonlinear_rho05.pdf")
    fig.savefig(out_path, bbox_inches="tight", transparent=True)
    print(f"Saved: {out_path}", flush=True)


# ------------------------------------------------------------------
# Run all
# ------------------------------------------------------------------
plot_stacked_nonlinear_resampled_vs_fixed_5000()
plot_rf_wd_nn_logloss_vs_epiw()
plot_rf_wd_nn_logloss_vs_epiw_rho05()
plot_stability_vs_n()
plot_epiw_vs_n_rho05()

print(f"\nJob completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)