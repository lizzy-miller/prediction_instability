import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve
from scipy.optimize import brentq

def _find_intercept(LP, target_rate):
    """
    Find intercept b0 such that mean(expit(LP + b0)) = target_rate.
    Returns 0.0 if target_rate is None (no adjustment).
    """
    if target_rate is None:
        return 0.0
    def f(b0):
        return expit(LP + b0).mean() - target_rate
    return brentq(f, -20, 20)


def generate_data(
    n,
    p=10,
    s=10,
    correlated=True,
    rho=0.3,
    seed_data=None,
    r=1.0,
    target_rate=None    # e.g. 0.20 for 20% event rate; None = no adjustment
):
    if s > p:
        raise ValueError("s (signal dims) must be <= p (total dims).")
    if seed_data is None:
        raise ValueError("seed_data must be provided to ensure reproducibility.")

    np.random.seed(54321)
    betas = np.random.normal(size=p)
    beta_true = np.zeros(p)
    beta_true[:s] = r * betas[:s] / np.linalg.norm(betas[:s])

    np.random.seed(seed_data)
    X = np.random.normal(size=(n, p))

    if correlated:
        Sigma = np.full((p, p), rho)
        np.fill_diagonal(Sigma, 1.0)
        L = np.linalg.cholesky(Sigma)
        X = X @ L.T

    LP = X @ beta_true

    # Find intercept on the POPULATION (large n) so it is stable across samples
    # We use a fixed large draw to estimate the population LP distribution
    np.random.seed(54321 + 1)
    X_pop = np.random.normal(size=(100_000, p))
    if correlated:
        X_pop = X_pop @ L.T
    LP_pop = X_pop @ beta_true
    b0 = _find_intercept(LP_pop, target_rate)

    p_true = expit(LP + b0)
    Y = np.random.binomial(1, p_true)

    cols = [f"X{j+1}" for j in range(p)]
    data = pd.DataFrame(X, columns=cols)
    data["Y"] = Y
    data["p"] = p_true

    return data


def generate_data_nonlinear(
    n,
    p=50,
    d=10,
    seed_data=None,
    r=1.0,
    target_rate=None    # e.g. 0.20 for 20% event rate; None = no adjustment
):
    if d >= p:
        raise ValueError("d (latent dims) must be < p (observed dims).")
    if seed_data is None:
        raise ValueError("seed_data must be provided to ensure reproducibility.")

    np.random.seed(54321)
    W = np.random.normal(scale=1.0 / np.sqrt(d), size=(p, d))
    beta_raw = np.random.normal(size=p)
    beta_true = r * beta_raw / np.linalg.norm(beta_raw)

    # Estimate intercept from population-level LP
    np.random.seed(54321 + 1)
    Z_pop = np.random.normal(size=(100_000, d))
    pre_pop = Z_pop @ W.T
    b = np.sqrt(2.0 / np.pi)
    a = 1.0 / np.sqrt(1.0 - 2.0 / np.pi)
    X_pop = a * (np.abs(pre_pop) - b)
    LP_pop = X_pop @ beta_true
    b0 = _find_intercept(LP_pop, target_rate)

    # Varying sample
    np.random.seed(seed_data)
    Z = np.random.normal(size=(n, d))
    pre = Z @ W.T
    X = a * (np.abs(pre) - b)

    LP = X @ beta_true
    p_true = expit(LP + b0)
    Y = np.random.binomial(1, p_true)

    cols = [f"X{j+1}" for j in range(p)]
    data = pd.DataFrame(X, columns=cols)
    data["Y"] = Y
    data["p"] = p_true
    return data

    # Calibration: mean absolute difference between mean predicted prob and observed freq
def calibration_error(y_true, y_prob, n_bins=10):
    fraction_of_positives, mean_predicted = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return np.mean(np.abs(fraction_of_positives - mean_predicted))


def PIW(df, across="individuals", alpha = 0.05):
    """
    Compute prediction interval width across simulation runs.
    
    across="individuals" : one PIW per individual, computed across runs (axis=0)
    across="runs"        : one PIW per run, computed across individuals (axis=1)
    """
    if across == "individuals":
        axis = 0
    elif across == "runs":
        axis = 1
    else:
        raise ValueError("across must be 'individuals' or 'runs'")
    
    return df.quantile(0.975, axis=axis) - df.quantile(0.025, axis=axis)

def best_threshold_roc(y_true, y_scores, method="youden"):
   """
   method:
   - 'youden' => maximize TPR - FPR
   - 'closest_topleft' => minimize distance to (FPR=0, TPR=1)
   """
   fpr, tpr, thr = roc_curve(y_true, y_scores)
   if method == "youden":
      j = tpr - fpr
      idx = np.argmax(j)
   elif method == "closest_topleft":
      dist = np.sqrt((1 - tpr)**2 + (fpr**2))
      idx = np.argmin(dist)
   else:
      raise ValueError("method must be 'youden' or 'closest_topleft'")
   return (
      float(thr[idx]),
      float(tpr[idx]),
      float(fpr[idx])
   )
   
def log_loss_matrix(df):
    """
    Compute per-observation log loss for each simulation replicate (row).
    df rows are replicates; each column is an individual observation.
    Returns a DataFrame of the same shape with log loss values.
    """
    p = df.clip(1e-15, 1 - 1e-15)  # avoid log(0)
    # Assuming the true labels are encoded in the population separately;
    # here we compute the self-entropy proxy: -p*log(p) - (1-p)*log(1-p)
    # If you have ground-truth labels y, replace with: -y*log(p) - (1-y)*log(1-p)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))

def generate_data_old(
    n=10,
    p=3,                    # total number of features you want 
    s=3,                    # number of "signal" features (fixed, <= p)
    snr_scale=1.0,          
    correlated=True,       # whether to correlate the first s features
    rho=0.3,                # correlation strength (if correlated=True)
    seed_data=None
):
    if seed_data is not None:
        np.random.seed(seed_data)

    if s > p:
        raise ValueError("s (signal dims) must be <= p (total dims).")

    # ----- 1) Generate X in R^p -----
    X = np.random.normal(size=(n, p))

    # Optional: correlate the first s features (leave the rest as iid noise)
    if correlated and s >= 2:
        Sigma_s = np.full((s, s), rho)
        np.fill_diagonal(Sigma_s, 1.0)
        L = np.linalg.cholesky(Sigma_s)
        X[:, :s] = X[:, :s] @ L.T

    # ----- 2) Define a true beta in R^p -----
    # Put signal in first s coords; extras are true zeros.
    beta_true = np.zeros(p)
    # Example: mimic your earlier directionality on 3 features
    base = np.array([1.0, -1.5, 0.5])
    beta_true[:min(s, 3)] = base[:min(s, 3)]

    # If s > 3, fill the remaining signal coords with small coefficients
    if s > 3:
        beta_true[3:s] = np.random.normal(loc=0.0, scale=0.25, size=s-3)

    # Optional scaling (useful if you want to keep effect sizes comparable)
    beta_true = snr_scale * beta_true

    # ----- 3) Generate Y from a well-specified logistic model -----
    LP = X @ beta_true
    p_true = expit(LP)
    Y = np.random.binomial(1, p_true)

    # ----- 4) Return data 
    cols = [f"X{j+1}" for j in range(p)]
    data = pd.DataFrame(X, columns=cols)
    data["Y"] = Y
    data["p"] = p_true

    return data
