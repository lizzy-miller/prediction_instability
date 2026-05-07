import argparse
import os
import numpy as np
import pandas as pd
from train import (run_log_model, run_one_layer_nn_model, run_random_forest_model,
                   run_gusto_log_model, run_gusto_one_layer_nn_model,
                   run_gusto_two_layer_nn_model, run_gusto_random_forest_model)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
from src import generate_data, generate_data_nonlinear, best_threshold_roc
from paths import data_dir, results_dir
from datetime import datetime

print(f"Job started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model_type",       type=str, required=True,
                    help="e.g., Logistic, OneLayerNN, TwoLayerNN, RandomForest")
parser.add_argument("--data_type",        type=str,
                    choices=["isotropic", "nonlinear", "gusto"], required=True)
parser.add_argument("--B",                type=int,   default=100)
parser.add_argument("--n_pop",            type=int,   default=10000)
parser.add_argument("--n",                type=int,   default=500)
parser.add_argument("--condition",        choices=["Resampled", "Fixed", "Both"], default="Resampled")
parser.add_argument("--epochs",           type=int,   default=1000)
parser.add_argument("--lr",               type=float, default=1e-1)
parser.add_argument("--patience",         type=int,   default=200)
parser.add_argument("--min_delta",        type=float, default=1e-4)
parser.add_argument("--threshold",        type=float, default=0.5)
parser.add_argument("--weight_decay",     type=float, default=0.0)
parser.add_argument("--save",             action="store_true")
parser.add_argument("--optimization",     type=str,   default="SGD",
                    help="e.g., LBFGS, SGD, Adam")
parser.add_argument("--h",                type=int,   default=10,
                    help="Hidden layer width for OneLayerNN")
parser.add_argument("--h2",               type=int,   default=10,
                    help="Second hidden layer width for TwoLayerNN")
parser.add_argument("--n_estimators",     type=int,   default=100)
parser.add_argument("--max_depth",        type=int,   default=None)
parser.add_argument("--max_features",     type=float, default=None)
parser.add_argument("--max_leaf_nodes",   type=int,   default=None)
parser.add_argument("--min_samples_leaf", type=int,   default=1)
parser.add_argument("--target_rate",      type=float, default=None,
                    help="Target event rate e.g. 0.20. Default None = no adjustment.")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Condition setup
# ---------------------------------------------------------------------------
print()
CONDITION_MAP = {
    "Resampled": (1,    None, "Resampled Training Data Condition"),
    "Fixed":     (None, 1,    "Fixed Training Data Condition"),
    "Both":      (None, None, "Resampled Training Data and Varying Random Seed Condition"),
}
if args.condition not in CONDITION_MAP:
    raise ValueError("Unknown Data Condition.")

seed_opt, seed_data, cond_label = CONDITION_MAP[args.condition]
print(cond_label)
print(f"Optimization Seed: {seed_opt}; Data Seed: {seed_data}")
print()

# Filename prefix for saved results
file_tag = "F_" if args.condition == "Fixed" else "R_" if args.condition == "Resampled" else "B_"

# ---------------------------------------------------------------------------
# DGP setup
# ---------------------------------------------------------------------------
rate_tag = f"_rate{args.target_rate}" if args.target_rate is not None else ""

if args.data_type == "isotropic":
    print("Generating isotropic data...", flush=True)
    correlated, rho, p, s, r = False, 0.0, 50, 50, 1.0
    d = None

    pop_path = data_dir("DGP", "isotropic", f"population{rate_tag}.csv")
    if os.path.exists(pop_path):
        print(f"Loading existing population from {pop_path}", flush=True)
        population = pd.read_csv(pop_path)
    else:
        print(f"Generating new population and saving to {pop_path}", flush=True)
        population = generate_data(n=args.n_pop, p=p, s=s, correlated=correlated,
                                   rho=rho, seed_data=0, target_rate=args.target_rate)
        os.makedirs(os.path.dirname(pop_path), exist_ok=True)
        population.to_csv(pop_path, index=False)

elif args.data_type == "nonlinear":
    print("Generating nonlinear data...", flush=True)
    p, d, r, s, correlated, rho = 50, 10, 1.0, None, False, 0.0

    pop_path = data_dir("DGP", "nonlinear", f"population{rate_tag}.csv")
    if os.path.exists(pop_path):
        print(f"Loading existing population from {pop_path}", flush=True)
        population = pd.read_csv(pop_path)
    else:
        print(f"Generating new population and saving to {pop_path}", flush=True)
        population = generate_data_nonlinear(n=args.n_pop, p=p, d=d, r=r,
                                             seed_data=0, target_rate=args.target_rate)
        os.makedirs(os.path.dirname(pop_path), exist_ok=True)
        population.to_csv(pop_path, index=False)

elif args.data_type == "gusto":
    scaled_path = data_dir("gusto", "gusto_scaled_data.csv")
    try:
        population = pd.read_csv(scaled_path)
        all_ids    = pd.Index(population["id"].values, name="id")
        X          = population.drop(columns=["id", "day30", "p_dev", "y_dev"])
        y          = population["day30"].values
        p_dev      = population["p_dev"].values
        y_dev      = population["y_dev"].values
        pop_threshold, _, _ = best_threshold_roc(y, p_dev)
        print(f"Loaded pre-scaled GUSTO data. Total Data Size: {len(y)}", flush=True)

    except FileNotFoundError:
        print("Loading GUSTO data...", flush=True)
        population = pd.read_csv(data_dir("gusto", "gusto.csv"))
        all_ids    = pd.Index(population["id"].values, name="id")
        X          = population.drop(columns=["id", "day30"])
        y          = population["day30"].values

        continuous_cols = ["age", "sysbp", "ste", "hrt"]
        X_dev = X.copy()
        X_dev[continuous_cols] = StandardScaler().fit_transform(X[continuous_cols])

        dev_model = LogisticRegression(penalty="l2", solver="lbfgs",
                                       max_iter=5000, random_state=0)
        dev_model.fit(X_dev, y)
        p_dev = dev_model.predict_proba(X_dev)[:, 1]
        print(f"Total Data Size: {len(y)}; Loss of Reference Model: {log_loss(y, p_dev):.4f}")

        pop_threshold, _, _ = best_threshold_roc(y, p_dev)
        y_dev = (p_dev >= pop_threshold).astype(int)

        # Save derived columns and scaled data for future runs
        pd.DataFrame({"p_dev": p_dev}, index=all_ids).to_csv(
            data_dir("gusto", "gusto_p_dev.csv"), index=True)
        pd.DataFrame({"y_dev": y_dev}, index=all_ids).to_csv(
            data_dir("gusto", "gusto_y_dev.csv"), index=True)

        scaled_data = population.copy()
        scaled_data[continuous_cols] = X_dev[continuous_cols]
        scaled_data["p_dev"] = p_dev
        scaled_data["y_dev"] = y_dev
        scaled_data.to_csv(scaled_path, index=False)
        print("Saved scaled data.", flush=True)

        X = X_dev

else:
    raise ValueError("Invalid data_type. Must be one of: isotropic, nonlinear, gusto.")

print()

# ---------------------------------------------------------------------------
# Train / val / test split
# ---------------------------------------------------------------------------
if args.data_type != "gusto":
    X_pop = population.drop(columns=["Y", "p"]).values.astype(np.float32)
    y_pop = population["Y"].values.astype(np.float32)

    if args.data_type == "nonlinear":
        validation_population = generate_data_nonlinear(
            n=500, p=p, d=d, r=r, seed_data=2, target_rate=args.target_rate)
    else:
        validation_population = generate_data(
            n=500, p=p, s=s, correlated=correlated, rho=rho,
            seed_data=2, target_rate=args.target_rate)

    X_val = validation_population.drop(columns=["Y", "p"]).values.astype(np.float32)
    y_val = validation_population["Y"].values.astype(np.float32)
    print(f"Successfully Generated Validation Population, size {len(y_val)}", flush=True)

else:
    idx = np.arange(len(y))
    idx_pool, idx_test = train_test_split(idx, test_size=0.2, stratify=y, random_state=54321)
    idx_train, idx_val = train_test_split(idx_pool, test_size=200,
                                          stratify=y[idx_pool], random_state=54321)
    print(f"Training: {len(idx_train)}; Val: {len(idx_val)}; Test: {len(idx_test)}", flush=True)

    X_train = X.loc[idx_train].values.astype(np.float32)
    y_train = y[idx_train].astype(np.float32)
    X_val   = X.loc[idx_val].values.astype(np.float32)
    y_val   = y[idx_val].astype(np.float32)
    X_test  = X.loc[idx_test].values.astype(np.float32)
    y_test  = y[idx_test].astype(np.float32)

    test_save_path = data_dir("gusto", "gusto_test_predictions.csv")
    if not os.path.exists(test_save_path):
        pd.DataFrame({
            "id":    all_ids[idx_test],
            "p_dev": p_dev[idx_test],
            "day30": y[idx_test],
        }).to_csv(test_save_path, index=False)
        print(f"Saved test predictions to {test_save_path}", flush=True)
    else:
        print(f"Test predictions already saved at {test_save_path}", flush=True)

# ---------------------------------------------------------------------------
# Shared kwargs
# ---------------------------------------------------------------------------
_common = dict(
    n=args.n, B=args.B, condition=args.condition,
    threshold=args.threshold, epochs=args.epochs, lr=args.lr,
    patience=args.patience, min_delta=args.min_delta,
    weight_decay=args.weight_decay, optimization=args.optimization,
)

if args.data_type == "isotropic":
    shared_kwargs = dict(**_common, p=p, s=s, correlated=correlated, rho=rho,
                         X_test=X_pop, y_test=y_pop, X_val=X_val, y_val=y_val,
                         target_rate=args.target_rate)

elif args.data_type == "nonlinear":
    shared_kwargs = dict(**_common, p=p, s=s, d=d, r=r, correlated=correlated, rho=rho,
                         X_test=X_pop, y_test=y_pop, X_val=X_val, y_val=y_val,
                         datatype=args.data_type, target_rate=args.target_rate)

elif args.data_type == "gusto":
    shared_kwargs_gusto = dict(**_common, X_train=X_train, y_train=y_train,
                                X_test=X_test, y_test=y_test, X_val=X_val, y_val=y_val,
                                threshold=pop_threshold)

# ---------------------------------------------------------------------------
# Model dispatch
# ---------------------------------------------------------------------------
rf_kwargs = dict(n_estimators=args.n_estimators, max_depth=args.max_depth,
                 max_features=args.max_features, min_samples_leaf=args.min_samples_leaf,
                 max_leaf_nodes=args.max_leaf_nodes)

if args.data_type == "gusto":
    if args.model_type == "Logistic":
        is_risk, os_risk, is_bp, os_bp = run_gusto_log_model(**shared_kwargs_gusto)
    elif args.model_type == "OneLayerNN":
        is_risk, os_risk, is_bp, os_bp = run_gusto_one_layer_nn_model(
            **shared_kwargs_gusto, h=args.h)
    elif args.model_type == "TwoLayerNN":
        is_risk, os_risk, is_bp, os_bp = run_gusto_two_layer_nn_model(
            **shared_kwargs_gusto, h=args.h, h2=args.h2)
    elif args.model_type == "RandomForest":
        is_risk, os_risk, is_bp, os_bp = run_gusto_random_forest_model(
            **shared_kwargs_gusto, **rf_kwargs)
    else:
        raise ValueError(f"Invalid model_type: {args.model_type}.")

else:
    print("Running Synthetic Data", flush=True)
    if args.model_type == "Logistic":
        is_risk, os_risk, is_bp, os_bp = run_log_model(**shared_kwargs)
    elif args.model_type == "OneLayerNN":
        is_risk, os_risk, is_bp, os_bp = run_one_layer_nn_model(**shared_kwargs, h=args.h)
    elif args.model_type == "RandomForest":
        is_risk, os_risk, is_bp, os_bp = run_random_forest_model(**shared_kwargs, **rf_kwargs)
    else:
        raise ValueError(f"Invalid model_type: {args.model_type}.")

# ---------------------------------------------------------------------------
# Build output file paths
# ---------------------------------------------------------------------------
tag1 = f"wd{args.weight_decay:g}_" if args.model_type in ("OneLayerNN", "TwoLayerNN") and args.weight_decay else ""
tag2 = f"_mf{args.max_features:g}" if args.model_type == "RandomForest" and args.max_features is not None else ""
tag3 = f"_{args.optimization}"      if args.model_type != "RandomForest" else ""
tag4 = (f"_h{args.h}"              if args.model_type == "OneLayerNN"   else
        f"_h{args.h}_h2{args.h2}"  if args.model_type == "TwoLayerNN"   else
        f"_md{args.max_depth}"     if args.model_type == "RandomForest" and args.max_depth is not None else "")
tag5 = f"_mln{args.max_leaf_nodes}" if args.model_type == "RandomForest" and args.max_leaf_nodes is not None else ""
tag6 = f"_ne{args.n_estimators}"    if args.model_type == "RandomForest" else ""
tag7 = f"_rate{args.target_rate}"   if args.target_rate is not None else ""

stem = f"{file_tag}{tag1}{{kind}}{tag2}{tag3}{tag4}{tag5}{tag6}{tag7}.csv"

if args.data_type == "gusto":
    def _out(kind):
        return results_dir(args.data_type, args.model_type, stem.format(kind=kind))
else:
    def _out(kind):
        return results_dir(args.data_type, args.model_type, f"n{args.n}", stem.format(kind=kind))

file_path_risk = _out("risk")
file_path_bp   = _out("bp")
print(file_path_bp)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
if args.save:
    os.makedirs(os.path.dirname(file_path_risk), exist_ok=True)
    pd.DataFrame(os_risk).to_csv(file_path_risk, index=False)
    pd.DataFrame(os_bp).to_csv(file_path_bp,   index=False)
    print(f"Saved to {file_path_risk} and {file_path_bp}")

print(f"Job completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)