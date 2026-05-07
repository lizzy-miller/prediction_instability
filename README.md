# Model Instability Diagnostics

A simulation framework for studying the **instability of binary classification models** — how much predictions vary across repeated training runs due to resampling, random initialization, or both. Supports logistic regression, shallow neural networks, and random forests on both synthetic and real-world (GUSTO) data.

---

## Overview

This repo investigates **prediction variance** in binary classifiers under three experimental conditions:

| Condition | Data | Optimization Seed |
|-----------|------|-------------------|
| `Resampled` | New sample each run | Fixed |
| `Fixed` | Same sample each run | Varies |
| `Both` | New sample each run | Varies |

Models are evaluated on out-of-sample AUC, log loss, accuracy, and calibration error across `B` simulation replications.

---

## File Structure

```
├── run_experiment.py                # CLI entry point — data setup, model dispatch, result saving
├── train.py                         # Training loops for all model types
├── models.py                        # PyTorch model definitions
├── src.py                           # Data generation and evaluation utilities
├── config.py                        # Plot colors and style settings
├── paths.py                         # Centralized path configuration
├── tables.py                        # Aggregate performance + instability tables (simulation data)
├── gusto_tables.py                  # Same tables for GUSTO-I
├── plots.py                         # Visualization scripts (simulation data)
├── plot_grid.py                     # Multi-condition grid plots
├── find_illustrative_individual.py  # Identifies individuals contrasting risk vs decision instability
├── requirements.txt
├── data/                            # Population CSVs and GUSTO data (not tracked by git)
├── results/                         # Output CSVs from run_experiment.py (not tracked by git)
├── plots/                           # Saved figures (not tracked by git)
└── tables/                          # Saved table text files (not tracked by git)
```

---

## Installation

```bash
git clone https://github.com/your-username/your-repo.git
cd your-repo
pip install -r requirements.txt
```

Python 3.9+ recommended. No GPU is required — all experiments were run on CPU.

---

## Path Configuration

All scripts resolve data and result paths relative to the repository root by default. To use a different base directory (e.g. an external drive or cluster scratch space), set the `BASE_DIR` environment variable before running any script:

```bash
export BASE_DIR=/path/to/your/data
```

This is handled by `paths.py`, which is imported by all scripts. No script contains hardcoded paths.

---

## Data

### Synthetic data (`isotropic`, `nonlinear`)

Synthetic populations are generated automatically on first run and cached to `data/DGP/{data_type}/population{rate_tag}.csv`. No manual setup is required.

**`isotropic`** — `p=50` features, all carrying signal, uncorrelated. True probabilities generated from a logistic model.

**`nonlinear`** — `p=50` observed features derived from `d=10` latent dimensions via a nonlinear transformation. The true model is linear in the latent space.

### GUSTO-I data (`gusto`)

The GUSTO-I trial data is not included in this repository. It is publicly available via the [`predtools`](https://cran.r-project.org/package=predtools) R package:

```r
install.packages("predtools")
data(gusto, package = "predtools")
write.csv(gusto, "gusto.csv", row.names = FALSE)
```

Place the resulting `gusto.csv` file at `data/gusto/gusto.csv`. On first run, `run_experiment.py` will scale the continuous features (`age`, `sysbp`, `ste`, `hrt`), fit a reference logistic model, and save a pre-processed `gusto_scaled_data.csv` to the same directory for use in subsequent runs.

---

## Reproducing Main Results

All main results use `B=100` replications. Approximate runtimes on CPU:

- Each synthetic experiment (one model × condition × sample size): **~1 minute**
- Most expensive GUSTO experiment (large neural network): **~1.5 hours**

### Step 1 — Run experiments

Run the following commands to generate and save all results underlying the main figures and tables.

**Nonlinear DGP — n = 500, 5000, 50000**

```bash
for N in 500 5000 50000; do
  for COND in Resampled Fixed; do

    python run_experiment.py --data_type nonlinear --model_type Logistic \
      --condition $COND --n $N --B 100 --optimization LBFGS --target_rate 0.5 --save

    python run_experiment.py --data_type nonlinear --model_type Logistic \
      --condition $COND --n $N --B 100 --optimization SGD --target_rate 0.5 --save

    python run_experiment.py --data_type nonlinear --model_type OneLayerNN \
      --condition $COND --n $N --B 100 --h 7 --optimization SGD --target_rate 0.5 --save

    python run_experiment.py --data_type nonlinear --model_type OneLayerNN \
      --condition $COND --n $N --B 100 --h 100 --optimization SGD --target_rate 0.5 --save

    python run_experiment.py --data_type nonlinear --model_type RandomForest \
      --condition $COND --n $N --B 100 \
      --max_features 0.3 --max_leaf_nodes 10 --n_estimators 500 \
      --target_rate 0.5 --save

    python run_experiment.py --data_type nonlinear --model_type RandomForest \
      --condition $COND --n $N --B 100 \
      --max_features 0.3 --max_leaf_nodes 1000 --n_estimators 500 \
      --target_rate 0.5 --save

  done
done
```

**GUSTO-I**

```bash
for COND in Resampled Fixed; do

  python run_experiment.py --data_type gusto --model_type Logistic \
    --condition $COND --B 100 --optimization LBFGS --save

  python run_experiment.py --data_type gusto --model_type OneLayerNN \
    --condition $COND --B 100 --h 7 --optimization Adam --weight_decay 0.001 --save

  python run_experiment.py --data_type gusto --model_type OneLayerNN \
    --condition $COND --B 100 --h 500 --optimization Adam --weight_decay 0.001 --save

  python run_experiment.py --data_type gusto --model_type RandomForest \
    --condition $COND --B 100 \
    --max_features 0.3 --max_leaf_nodes 10 --n_estimators 500 --save

  python run_experiment.py --data_type gusto --model_type RandomForest \
    --condition $COND --B 100 \
    --max_features 0.3 --max_leaf_nodes 1000 --n_estimators 500 --save

done
```

### Step 2 — Generate figures

| Figure | Command |
|--------|---------|
| Prediction interval lens plot | `python plots.py --data_type nonlinear --n 5000 --condition Fixed --target_rate 0.5 --plots pi_lens --save` |
| ePIW + eDFR vs true risk (stacked, Resampled vs Fixed) | `python plot_grid.py` |
| Log loss vs ePIW scatter (varying RF / NN hyperparameters) | `python plot_grid.py` |
| ePIW vs sample size | `python plot_grid.py` |

`plot_grid.py` requires Step 1 results to be saved and generates all grid figures in a single call.

For the full suite of additional diagnostic plots (variance, MSE, eDFR curves, AUC, calibration, etc.):

```bash
python plots.py --data_type nonlinear --n 5000 --condition Fixed --target_rate 0.5 --plots all --save
```

### Step 3 — Generate tables

```bash
# Nonlinear DGP
python tables.py --data_type nonlinear --n 5000 --target_rate 0.5 --save

# GUSTO-I
python gusto_tables.py --save
```

---

## CLI Reference

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_type` | `Logistic`, `OneLayerNN`, `TwoLayerNN`, `RandomForest` | required |
| `--data_type` | `isotropic`, `nonlinear`, `gusto` | required |
| `--condition` | `Resampled`, `Fixed`, `Both` | `Resampled` |
| `--n` | Training sample size | `500` |
| `--B` | Number of simulation replications | `100` |
| `--optimization` | `SGD`, `Adam`, `LBFGS` (logistic only) | `SGD` |
| `--epochs` | Max training epochs | `1000` |
| `--lr` | Learning rate | `0.1` |
| `--patience` | Early stopping patience | `200` |
| `--weight_decay` | L2 regularization | `0.0` |
| `--h` | Hidden units in first layer (NN models) | `10` |
| `--h2` | Hidden units in second layer (TwoLayerNN) | `10` |
| `--n_estimators` | Number of trees (RandomForest) | `100` |
| `--max_depth` | Max tree depth (RandomForest) | `None` |
| `--max_features` | Max features per split (RandomForest) | `None` |
| `--max_leaf_nodes` | Max leaf nodes (RandomForest) | `None` |
| `--target_rate` | Target event rate for intercept adjustment, e.g. `0.5` | `None` |
| `--save` | Save output CSVs to disk | `False` |

---

## Models

| Name | Class | Description |
|------|-------|-------------|
| `Logistic` | `LogisticNN` | Single linear layer; supports SGD and LBFGS |
| `OneLayerNN` | `One_Layer_NN` | One hidden layer with ReLU activation |
| `TwoLayerNN` | `Two_Layer_NN` | Two hidden layers with ELU activation |
| `RandomForest` | sklearn `RandomForestClassifier` | Ensemble of decision trees |

All neural networks are implemented in PyTorch and initialized from zero (logistic) or random (NN) weights.

---

## Outputs

Results are saved as CSVs where each row is a simulation replicate and each column is an individual observation:

- `risk.csv` — out-of-sample predicted probabilities
- `bp.csv` — out-of-sample binary predictions at the chosen threshold

File names encode the full experiment configuration, e.g. `F_risk_SGD_h7_rate0.5.csv` = Fixed condition, SGD optimizer, hidden size 7, target rate 0.5.

---

## Citation

If you use this code in your research, please cite:

```
@misc{yourname2025,
  author = {Your Name},
  title  = {Model Instability Diagnostics},
  year   = {2025},
  url    = {https://github.com/your-username/your-repo}
}
```
