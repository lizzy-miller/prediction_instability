from models import LogisticNN, One_Layer_NN, Two_Layer_NN
from src import generate_data, generate_data_nonlinear, calibration_error
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss



def train_lbfgs_logistic(
    model,
    loss_fn,
    X_train_tensor,
    y_train_tensor,
    X_val_tensor=None,
    y_val_tensor=None,
    weight_decay=0.0,
    max_iter=50,
    history_size=30,
    lr=1.0,
):
    """
    Train a (logistic) neural network using full-batch LBFGS.

    Returns
    -------
    val_loss : float or None
        Validation loss if validation data is provided.
    """
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=lr,
        max_iter=max_iter,
        history_size=history_size,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        logits = model(X_train_tensor)
        loss = loss_fn(logits, y_train_tensor)
        # Optional L2 penalty (explicit, deterministic)
        if (weight_decay is not None) and (weight_decay > 0):
            l2 = 0.0
            for p in model.parameters():
                l2 = l2 + (p ** 2).sum()
            loss = loss + 0.5 * float(weight_decay) * l2
        loss.backward()
        return loss

    model.train()
    optimizer.step(closure)

    # Optional validation evaluation
    val_loss = None
    if X_val_tensor is not None and y_val_tensor is not None:
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = loss_fn(val_logits, y_val_tensor).item()

    return val_loss


def run_log_model(n, condition, p, s, correlated, rho, B, X_test, y_test, X_val,
                  y_val, threshold,
                  epochs=1000,
                  optimization="LBFGS", lr=1e-1,
                  patience=100, min_delta=1e-4, weight_decay = 0.0, d = None, datatype=None, r = None, target_rate=None):

    """Run Logistic Regression model with choice of data and optimization parameters.
    Returns lists of in-sample and out-of-sample predicted probabilities and binary predictions."""

    print("Running Logistic Regression Model", flush=True)
    print("Test Size:", len(X_test), flush=True)
    print("Optimization:", optimization, flush=True)
    print("Weight Decay:", weight_decay, flush=True)
    print("Training Size:", n, flush=True)
    print("Target Rate:", target_rate if target_rate is not None else "None (unconstrained)", flush=True)  # <-- add

    
    is_risk = []
    os_risk = []
    is_bp = []
    os_bp = []
    is_losses = []
    os_losses = []

    for i in range(B):
        
        if condition == 'Resampled':
            seed_data_model = i
            seed_opt_model = 1
            
            if i < 10:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)
        
        elif condition == 'Fixed':
            seed_data_model = 1
            seed_opt_model = i
            if i < 10:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)  
                
        elif condition == 'Both':
            seed_data_model = i
            seed_opt_model = i
            
            if i < 10:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)  

        np.random.seed(seed_data_model) # Controls data
        torch.manual_seed(seed_opt_model) # Controls Weights
        
        if datatype == "nonlinear":
            base_sample = generate_data_nonlinear(
                n=n, p=p, d=d, r=r,
                seed_data=seed_data_model,
                target_rate=target_rate      
            )
        else:
            base_sample = generate_data(
                n=n, p=p, s=s, correlated=correlated, rho=rho,
                seed_data=seed_data_model,
                target_rate=target_rate     
            )

        X_train_np = base_sample.drop(columns=["Y", "p"]).values.astype(np.float32)
        y_train_np = base_sample["Y"].values.astype(np.float32)

        X_test_np = X_test.astype(np.float32)
        y_test_np = y_test.astype(np.float32)

        X_val_np = X_val.astype(np.float32)
        y_val_np = y_val.astype(np.float32)

        X_train_tensor = torch.from_numpy(X_train_np)
        y_train_tensor = torch.from_numpy(y_train_np).view(-1, 1)
        X_test_tensor = torch.from_numpy(X_test_np)
        y_test_tensor = torch.from_numpy(y_test_np).view(-1, 1)
        X_val_tensor = torch.from_numpy(X_val_np)
        y_val_tensor = torch.from_numpy(y_val_np).view(-1, 1)

        input_dim = X_train_np.shape[1]

        model = LogisticNN(input_dim=input_dim, seed_opt=seed_opt_model)

        loss_fn = torch.nn.BCEWithLogitsLoss()

        if optimization == "LBFGS":
            train_lbfgs_logistic(
                model=model,
                loss_fn=loss_fn,
                X_train_tensor=X_train_tensor,
                y_train_tensor=y_train_tensor,
                X_val_tensor=X_val_tensor,
                y_val_tensor=y_val_tensor,
                weight_decay=weight_decay,
                max_iter=epochs,
            )

        elif optimization == "SGD":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay = weight_decay)
            best_val = float("inf")
            best_state = None
            wait = 0

            model.train()

            for epoch in range(epochs):
                optimizer.zero_grad()
                outputs = model(X_train_tensor)
                loss = loss_fn(outputs, y_train_tensor)
                loss.backward()
                optimizer.step()

                # --- Val Step ---
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor)
                    val_loss = loss_fn(val_outputs, y_val_tensor).item()
                model.train()

                if val_loss < best_val - min_delta:
                    best_val = val_loss
                    best_state = model.state_dict()
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print(f"Early stopping at epoch {epoch+1} | Best Val Loss: {best_val:.4f}", flush =True)
                        break

            if best_state is not None:
                model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            is_probs = torch.sigmoid(model(X_train_tensor)).squeeze(1).cpu().numpy()
            oos_probs = torch.sigmoid(model(X_test_tensor)).squeeze(1).cpu().numpy()

            is_loss = loss_fn(model(X_train_tensor), y_train_tensor).item()
            os_loss = loss_fn(model(X_test_tensor), y_test_tensor).item()
                

        is_risk.append(is_probs)
        os_risk.append(oos_probs)
        is_bp.append((is_probs >= threshold).astype(int))
        os_bp.append((oos_probs >= threshold).astype(int))
        is_losses.append(is_loss)
        os_losses.append(os_loss)
            
        
    ######################
    # --- Per-run metrics
    ######################
    train_accs = [np.mean(bp == y_train_np) for bp in is_bp]
    test_accs  = [np.mean(bp == y_test_np) for bp in os_bp]

    train_aucs = [roc_auc_score(y_train_np, risk) for risk in is_risk]
    test_aucs  = [roc_auc_score(y_test_np, risk) for risk in os_risk]

    train_cals = [calibration_error(y_train_np, risk) for risk in is_risk]
    test_cals  = [calibration_error(y_test_np, risk) for risk in os_risk]

    # --- Print aggregate metrics with variance
    print(f"\n{'Metric':<30} {'Train Mean':>12} {'Train Var':>12} {'Test Mean':>12} {'Test Var':>12}", flush=True)
    print("-" * 80, flush=True)
    print(f"{'Log Loss':<30} {np.mean(is_losses):>12.4f} {np.var(is_losses):>12.4f} {np.mean(os_losses):>12.4f} {np.var(os_losses):>12.4f}", flush=True)
    print(f"{'Accuracy':<30} {np.mean(train_accs):>12.4f} {np.var(train_accs):>12.4f} {np.mean(test_accs):>12.4f} {np.var(test_accs):>12.4f}", flush=True)
    print(f"{'AUC':<30} {np.mean(train_aucs):>12.4f} {np.var(train_aucs):>12.4f} {np.mean(test_aucs):>12.4f} {np.var(test_aucs):>12.4f}", flush=True)
    print(f"{'Calibration Error (MAE)':<30} {np.mean(train_cals):>12.4f} {np.var(train_cals):>12.4f} {np.mean(test_cals):>12.4f} {np.var(test_cals):>12.4f}", flush=True)
    
    
    return is_risk, os_risk, is_bp, os_bp

def run_one_layer_nn_model(n, p, s, correlated, rho, B, X_test, y_test, X_val,
                           y_val, threshold, condition,
                           h=10,                    # hidden layer width
                           epochs=1000,
                           optimization="SGD", lr=1e-3,
                           patience=100, min_delta=1e-4, weight_decay=0.0, datatype=None, d = None, r = None, target_rate=None):
    """Run One-Layer Neural Network model with choice of data and optimization parameters.
    h controls the number of hidden units, which sets the parameter count:
        total params = (input_dim * h + h) + (h * 1 + 1) = h*(input_dim + 2) + 1
    Returns lists of in-sample and out-of-sample predicted probabilities and binary predictions."""

    is_risk = []
    os_risk = []
    is_bp = []
    os_bp = []
    is_losses = []
    os_losses = []
    
    print("Running One-Layer Neural Network Model", flush=True)
    print("Target Rate:", target_rate if target_rate is not None else "None (unconstrained)", flush=True)  # <-- add


    for i in range(B):
            
        if condition == 'Resampled':
            seed_data_model = i
            seed_opt_model = 1
            
            if i < 10:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)
        
        elif condition == 'Fixed':
            seed_data_model = 1
            seed_opt_model = i
            if i < 10:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)  
                
        elif condition == 'Both':
            seed_data_model = i
            seed_opt_model = i
            
            if i < 10:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)  

    
        torch.manual_seed(seed_opt_model)
        np.random.seed(seed_opt_model)
        
        if datatype == "nonlinear":
            base_sample = generate_data_nonlinear(
                n=n, p=p, d=d, r=r,
                seed_data=seed_data_model,
                target_rate=target_rate     
            )
        else:
            base_sample = generate_data(
                n=n, p=p, s=s, correlated=correlated, rho=rho,
                seed_data=seed_data_model,
                target_rate=target_rate       
            )

        X_train_np = base_sample.drop(columns=["Y", "p"]).values.astype(np.float32)
        y_train_np = base_sample["Y"].values.astype(np.float32)

        X_test_np = X_test.astype(np.float32)
        y_test_np = y_test.astype(np.float32)

        X_val_np = X_val.astype(np.float32)
        y_val_np = y_val.astype(np.float32)

        X_train_tensor = torch.from_numpy(X_train_np)
        y_train_tensor = torch.from_numpy(y_train_np).view(-1, 1)
        X_test_tensor = torch.from_numpy(X_test_np)
        y_test_tensor = torch.from_numpy(y_test_np).view(-1, 1)
        X_val_tensor = torch.from_numpy(X_val_np)
        y_val_tensor = torch.from_numpy(y_val_np).view(-1, 1)

        input_dim = X_train_np.shape[1]
        total_params = h * (input_dim + 2) + 1
        if i == 0:
            print(f"  Model params: {total_params} (input_dim={input_dim}, h={h})", flush=True)
            print(f"Weight Decay: {weight_decay}", flush=True)

        model = One_Layer_NN(
            input_dim=input_dim,
            h=h,
            seed_opt=seed_opt_model
        )

        loss_fn = torch.nn.BCEWithLogitsLoss()
        
        if i == 0:
            total_params = sum(param.numel() for param in model.parameters())
            print(f"  Run {i+1}/{B} | input_dim={input_dim} | h={h} | total_params={total_params} | gamma={total_params/len(X_train_np):.3f}", flush=True)
        

        if optimization == "SGD":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
            best_val = float("inf")
            best_state = None
            wait = 0

            model.train()

            for epoch in range(epochs):
                optimizer.zero_grad()
                outputs = model(X_train_tensor)
                loss = loss_fn(outputs, y_train_tensor)
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor)
                    val_loss = loss_fn(val_outputs, y_val_tensor).item()
                model.train()

                if val_loss < best_val - min_delta:
                    best_val = val_loss
                    best_state = model.state_dict()
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print(f"  Early stopping at epoch {epoch+1} | Best Val Loss: {best_val:.4f}", flush=True)
                        break

            if best_state is not None:
                model.load_state_dict(best_state)

        elif optimization == "Adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            best_val = float("inf")
            best_state = None
            wait = 0

            model.train()

            for epoch in range(epochs):
                optimizer.zero_grad()
                outputs = model(X_train_tensor)
                loss = loss_fn(outputs, y_train_tensor)
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor)
                    val_loss = loss_fn(val_outputs, y_val_tensor).item()
                    if i < 10 and epoch % 100 == 0:
                        print(f"  Epoch {epoch+1} | Val Loss: {val_loss:.4f}", flush=True)
                model.train()

                if val_loss < best_val - min_delta:
                    best_val = val_loss
                    best_state = model.state_dict()
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print(f"  Early stopping at epoch {epoch+1} | Best Val Loss: {best_val:.4f}", flush=True)
                        break

            if best_state is not None:
                model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            is_probs = torch.sigmoid(model(X_train_tensor)).squeeze(1).cpu().numpy()
            oos_probs = torch.sigmoid(model(X_test_tensor)).squeeze(1).cpu().numpy()
            is_loss = loss_fn(model(X_train_tensor), y_train_tensor).item()
            os_loss = loss_fn(model(X_test_tensor), y_test_tensor).item()

        is_risk.append(is_probs)
        os_risk.append(oos_probs)
        is_bp.append((is_probs >= threshold).astype(int))
        os_bp.append((oos_probs >= threshold).astype(int))
        is_losses.append(is_loss)
        os_losses.append(os_loss)

    ######################
    # --- Per-run metrics
    ######################
    train_accs = [np.mean(bp == y_train_np) for bp in is_bp]
    test_accs  = [np.mean(bp == y_test_np) for bp in os_bp]

    train_aucs = [roc_auc_score(y_train_np, risk) for risk in is_risk]
    test_aucs  = [roc_auc_score(y_test_np, risk) for risk in os_risk]

    train_cals = [calibration_error(y_train_np, risk) for risk in is_risk]
    test_cals  = [calibration_error(y_test_np, risk) for risk in os_risk]

    # --- Print aggregate metrics with variance
    print(f"\n{'Metric':<30} {'Train Mean':>12} {'Train Var':>12} {'Test Mean':>12} {'Test Var':>12}", flush=True)
    print("-" * 80, flush=True)
    print(f"{'Log Loss':<30} {np.mean(is_losses):>12.4f} {np.var(is_losses):>12.4f} {np.mean(os_losses):>12.4f} {np.var(os_losses):>12.4f}", flush=True)
    print(f"{'Accuracy':<30} {np.mean(train_accs):>12.4f} {np.var(train_accs):>12.4f} {np.mean(test_accs):>12.4f} {np.var(test_accs):>12.4f}", flush=True)
    print(f"{'AUC':<30} {np.mean(train_aucs):>12.4f} {np.var(train_aucs):>12.4f} {np.mean(test_aucs):>12.4f} {np.var(test_aucs):>12.4f}", flush=True)
    print(f"{'Calibration Error (MAE)':<30} {np.mean(train_cals):>12.4f} {np.var(train_cals):>12.4f} {np.mean(test_cals):>12.4f} {np.var(test_cals):>12.4f}", flush=True)
    

    return is_risk, os_risk, is_bp, os_bp

def run_random_forest_model(n, p, s, correlated, rho, B, X_test, y_test, X_val,
                            y_val, threshold, condition,
                            n_estimators=100, max_depth=None,
                            max_features=None, min_samples_leaf=1,
                            datatype=None, d = None, r = None, target_rate=None, max_leaf_nodes=None, **kwargs):
    """Run Random Forest model with choice of data parameters.
    seed_opt controls random_state of the RF (bootstrap/feature sampling).
    seed_data controls training data generation.
    Returns lists of in-sample and out-of-sample predicted probabilities and binary predictions."""

    print("Running Random Forest Model", flush=True)
    print(f"Max Depth: {max_depth}", flush=True)
    print(f"Max Features: {max_features}", flush=True)
    print("Target Rate:", target_rate if target_rate is not None else "None (unconstrained)", flush=True)  # <-- add
    print(f"Max Leaf Nodes: {max_leaf_nodes}", flush=True)

    is_risk = []
    os_risk = []
    is_bp = []
    os_bp = []
    is_losses = []
    os_losses = []

    loss_fn = torch.nn.BCEWithLogitsLoss()

    for i in range(B):

        if condition == 'Resampled':
            seed_data_model = i
            seed_opt_model = 1
            
            if i < 10 or i % 10 == 0:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)
        
        elif condition == 'Fixed':
            seed_data_model = 1
            seed_opt_model = i
            if i < 10 or i % 10 == 0:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)  
                
        elif condition == 'Both':
            seed_data_model = i
            seed_opt_model = i
            
            if i < 10 or i % 10 == 0:
                print(f"Run {i}/{B} | Data Seed: {seed_data_model} | Optimization Seed: {seed_opt_model}", flush=True)  

    
        np.random.seed(seed_opt_model)

        if datatype == "nonlinear":
            base_sample = generate_data_nonlinear(
                n=n, p=p, d=d, r=r,
                seed_data=seed_data_model,
                target_rate=target_rate     
            )
        else:
            base_sample = generate_data(
                n=n, p=p, s=s, correlated=correlated, rho=rho,
                seed_data=seed_data_model,
                target_rate=target_rate       
            )

        X_train_np = base_sample.drop(columns=["Y", "p"]).values.astype(np.float32)
        y_train_np = base_sample["Y"].values.astype(np.float32)

        X_test_np = X_test.astype(np.float32)
        y_test_np = y_test.astype(np.float32)

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            random_state=seed_opt_model,
            max_leaf_nodes=max_leaf_nodes,
            n_jobs=-1,
        )

        model.fit(X_train_np, y_train_np)

        is_probs  = model.predict_proba(X_train_np)[:, 1]
        oos_probs = model.predict_proba(X_test_np)[:, 1]

        # Log loss via BCE (consistent with other models)
        is_probs_tensor  = torch.tensor(is_probs,  dtype=torch.float32).unsqueeze(1)
        oos_probs_tensor = torch.tensor(oos_probs, dtype=torch.float32).unsqueeze(1)
        y_train_tensor   = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)
        y_test_tensor    = torch.tensor(y_test_np,  dtype=torch.float32).unsqueeze(1)

        # BCEWithLogitsLoss expects logits, so use BCELoss on probabilities instead
        bce = torch.nn.BCELoss()
        is_loss  = bce(is_probs_tensor,  y_train_tensor).item()
        os_loss  = bce(oos_probs_tensor, y_test_tensor).item()

        is_risk.append(is_probs)
        os_risk.append(oos_probs)
        is_bp.append((is_probs  >= threshold).astype(int))
        os_bp.append((oos_probs >= threshold).astype(int))
        is_losses.append(is_loss)
        os_losses.append(os_loss)

    ######################
    # --- Per-run metrics
    ######################
    train_accs = [np.mean(bp == y_train_np) for bp in is_bp]
    test_accs  = [np.mean(bp == y_test_np)  for bp in os_bp]

    train_aucs = [roc_auc_score(y_train_np, risk) for risk in is_risk]
    test_aucs  = [roc_auc_score(y_test_np,  risk) for risk in os_risk]

    train_cals = [calibration_error(y_train_np, risk) for risk in is_risk]
    test_cals  = [calibration_error(y_test_np,  risk) for risk in os_risk]

    print(f"\n{'Metric':<30} {'Train Mean':>12} {'Train Var':>12} {'Test Mean':>12} {'Test Var':>12}", flush=True)
    print("-" * 80, flush=True)
    print(f"{'Log Loss':<30} {np.mean(is_losses):>12.4f} {np.var(is_losses):>12.4f} {np.mean(os_losses):>12.4f} {np.var(os_losses):>12.4f}", flush=True)
    print(f"{'Accuracy':<30} {np.mean(train_accs):>12.4f} {np.var(train_accs):>12.4f} {np.mean(test_accs):>12.4f} {np.var(test_accs):>12.4f}", flush=True)
    print(f"{'AUC':<30} {np.mean(train_aucs):>12.4f} {np.var(train_aucs):>12.4f} {np.mean(test_aucs):>12.4f} {np.var(test_aucs):>12.4f}", flush=True)
    print(f"{'Calibration Error (MAE)':<30} {np.mean(train_cals):>12.4f} {np.var(train_cals):>12.4f} {np.mean(test_cals):>12.4f} {np.var(test_cals):>12.4f}", flush=True)

    return is_risk, os_risk, is_bp, os_bp



def _to_numpy(arr):
    """Accept DataFrame, Series, or ndarray and return float32 ndarray."""
    import pandas as pd
    if isinstance(arr, (pd.DataFrame, pd.Series)):
        return arr.values.astype(np.float32)
    return np.asarray(arr, dtype=np.float32)

def run_gusto_log_model(B, n, X_test, y_test, X_val, y_val, X_train, y_train,
                        threshold, condition, weight_decay=0.0,
                        epochs=1000, optimization="sklearn", lr=1e-1,
                        patience=100, min_delta=1e-4):


    print('Running Logistic Regression Model on GUSTO data (sklearn)', flush=True)
    print("Test Size:", len(X_test), flush=True)
    print("Weight Decay:", weight_decay, flush=True)
    #print(f"C (1/weight_decay): {C:.4f}", flush=True)
    print("Training Size:", n, flush=True)
    print("Validation Size:", len(X_val), flush=True)
    print("Threshold:", threshold, flush=True)

    is_risk, os_risk, is_bp, os_bp = [], [], [], []
    is_losses, os_losses = [], []

    X_train_original = np.asarray(X_train, dtype=np.float32)
    y_train_original = np.asarray(y_train, dtype=np.float32)
    X_test_np = np.asarray(X_test, dtype=np.float32)
    y_test_np = np.asarray(y_test, dtype=np.float32)

    for i in range(B):

        if condition == 'Resampled':
            seed_data_model = i
            seed_opt_model  = 1
            _, idx = train_test_split(
                np.arange(len(X_train_original)),
                test_size=n,
                stratify=y_train_original,
                random_state=seed_data_model
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]

        elif condition == 'Fixed':
            seed_opt_model  = i
            X_train_np = X_train_original.copy()
            y_train_np = y_train_original.copy()

        elif condition == 'Both':
            seed_data_model = i
            seed_opt_model  = i
            idx = np.random.RandomState(seed_data_model).choice(
                len(X_train_original), size=n, replace=False
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]

        else:
            raise ValueError(f"Unknown condition: {condition}")

        if i % 10 == 0:
            print(f"Run {i}/{B}", flush=True)

        model = LogisticRegression(
            penalty="l2",
            solver="lbfgs",
            max_iter=5000,
            random_state=seed_opt_model,
        )
        model.fit(X_train_np, y_train_np)

        is_probs  = model.predict_proba(X_train_np)[:, 1]
        oos_probs = model.predict_proba(X_test_np)[:, 1]
        is_loss   = log_loss(y_train_np, is_probs)
        os_loss   = log_loss(y_test_np,  oos_probs)

        is_risk.append(is_probs)
        os_risk.append(oos_probs)
        is_bp.append((is_probs  >= threshold).astype(int))
        os_bp.append((oos_probs >= threshold).astype(int))
        is_losses.append(is_loss)
        os_losses.append(os_loss)

    ######################
    # --- Per-run metrics
    ######################
    train_accs = [np.mean(bp == y_train_np) for bp in is_bp]
    test_accs  = [np.mean(bp == y_test_np)  for bp in os_bp]
    train_aucs = [roc_auc_score(y_train_np, risk) for risk in is_risk]
    test_aucs  = [roc_auc_score(y_test_np,  risk) for risk in os_risk]
    train_cals = [calibration_error(y_train_np, risk) for risk in is_risk]
    test_cals  = [calibration_error(y_test_np,  risk) for risk in os_risk]

    print(f"\n{'Metric':<30} {'Train Mean':>12} {'Train Var':>12} {'Test Mean':>12} {'Test Var':>12}", flush=True)
    print("-" * 80, flush=True)
    print(f"{'Log Loss':<30} {np.mean(is_losses):>12.4f} {np.var(is_losses):>12.4f} {np.mean(os_losses):>12.4f} {np.var(os_losses):>12.4f}", flush=True)
    print(f"{'Accuracy':<30} {np.mean(train_accs):>12.4f} {np.var(train_accs):>12.4f} {np.mean(test_accs):>12.4f} {np.var(test_accs):>12.4f}", flush=True)
    print(f"{'AUC':<30} {np.mean(train_aucs):>12.4f} {np.var(train_aucs):>12.4f} {np.mean(test_aucs):>12.4f} {np.var(test_aucs):>12.4f}", flush=True)
    print(f"{'Calibration Error (MAE)':<30} {np.mean(train_cals):>12.4f} {np.var(train_cals):>12.4f} {np.mean(test_cals):>12.4f} {np.var(test_cals):>12.4f}", flush=True)

    return is_risk, os_risk, is_bp, os_bp

        
def run_gusto_one_layer_nn_model(B, n, X_test, y_test, X_val, y_val, threshold, condition,
                                  X_train, y_train, h=10,
                                  weight_decay=0.0, epochs=1000, optimization="SGD",
                                  lr=1e-3, patience=100, min_delta=1e-4, **kwargs):

    print('Running One-Layer Neural Network Model on GUSTO data', flush=True)
    print(f"Hidden Units: {h} | Optimization: {optimization} | Weight Decay: {weight_decay}", flush=True)
    print("Learning rate:", lr, flush=True)
    print("Training Size:", n, flush=True)
    print("Validation Size:", len(X_val), flush=True)
    #print("Threshold:", threshold, flush=True)
    print("Patience:", patience, flush=True)


    is_risk, os_risk, is_bp, os_bp = [], [], [], []
    is_losses, os_losses = [], []

    X_train_original = _to_numpy(X_train)
    y_train_original = _to_numpy(y_train)
    X_test_np  = np.asarray(X_test, dtype=np.float32)
    y_test_np  = np.asarray(y_test, dtype=np.float32)
    X_val_np   = np.asarray(X_val,  dtype=np.float32)
    y_val_np   = np.asarray(y_val,  dtype=np.float32)

    for i in range(B):

        if condition == 'Resampled':
            seed_data_model = i
            seed_opt_model  = 1
            _, idx = train_test_split(
                np.arange(len(X_train_original)),
                test_size=n,
                stratify=y_train_original,
                random_state=seed_data_model
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]
        elif condition == 'Fixed':
            seed_opt_model = i
            X_train_np = X_train_original.copy()
            y_train_np = y_train_original.copy()
        elif condition == 'Both':
            seed_data_model = i
            seed_opt_model  = i
            idx = np.random.RandomState(seed_data_model).choice(
                len(X_train_original), size=n, replace=False
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]
        else:
            raise ValueError(f"Unknown condition: {condition}")

        if i % 10 == 0:
            print(f"Run {i}/{B}", flush=True)

        torch.manual_seed(seed_opt_model)
        np.random.seed(seed_opt_model)

        X_train_tensor = torch.from_numpy(X_train_np)
        y_train_tensor = torch.from_numpy(y_train_np).view(-1, 1)
        X_test_tensor  = torch.from_numpy(X_test_np)
        y_test_tensor  = torch.from_numpy(y_test_np).view(-1, 1)
        X_val_tensor   = torch.from_numpy(X_val_np)
        y_val_tensor   = torch.from_numpy(y_val_np).view(-1, 1)

        input_dim = X_train_np.shape[1]
        if i == 0:
            total_params = h * (input_dim + 2) + 1
            print(f"  input_dim={input_dim} | h={h} | params≈{total_params}", flush=True)

        model   = One_Layer_NN(input_dim=input_dim, h=h, seed_opt=seed_opt_model)
        
        loss_fn = torch.nn.BCEWithLogitsLoss()

        if optimization == "SGD":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimization == "Adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimization: {optimization}")

        best_val, best_state, wait = float("inf"), None, 0
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss_fn(model(X_train_tensor), y_train_tensor).backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_val_tensor), y_val_tensor).item()
            model.train()

            if val_loss < best_val - min_delta:
                best_val, best_state, wait = val_loss, model.state_dict(), 0
            else:
                wait += 1
                if wait >= patience:
                    if i < 10:
                        print(f"  Early stopping at epoch {epoch+1} | Best Val Loss: {best_val:.4f}", flush=True)
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            is_probs  = torch.sigmoid(model(X_train_tensor)).squeeze(1).cpu().numpy()
            oos_probs = torch.sigmoid(model(X_test_tensor)).squeeze(1).cpu().numpy()
            val_probs = torch.sigmoid(model(X_val_tensor)).squeeze(1).cpu().numpy()
            is_loss   = loss_fn(model(X_train_tensor), y_train_tensor).item()
            os_loss   = loss_fn(model(X_test_tensor),  y_test_tensor).item()
            
        # --- Per-run threshold from validation set
        #threshold, _, _ = best_threshold_roc(y_val_np, val_probs)
        #if i < 10:
         #   print(f"  Run {i} | Val threshold: {threshold:.4f} | Val Loss: {best_val:.4f}", flush=True)

        is_risk.append(is_probs);  os_risk.append(oos_probs)
        is_bp.append((is_probs  >= threshold).astype(int))
        os_bp.append((oos_probs >= threshold).astype(int))
        is_losses.append(is_loss); os_losses.append(os_loss)

    train_accs = [np.mean(bp == y_train_np) for bp in is_bp]
    test_accs  = [np.mean(bp == y_test_np)  for bp in os_bp]
    train_aucs = [roc_auc_score(y_train_np, r) for r in is_risk]
    test_aucs  = [roc_auc_score(y_test_np,  r) for r in os_risk]
    train_cals = [calibration_error(y_train_np, r) for r in is_risk]
    test_cals  = [calibration_error(y_test_np,  r) for r in os_risk]

    print(f"\n{'Metric':<30} {'Train Mean':>12} {'Train Var':>12} {'Test Mean':>12} {'Test Var':>12}", flush=True)
    print("-" * 80, flush=True)
    print(f"{'Log Loss':<30} {np.mean(is_losses):>12.4f} {np.var(is_losses):>12.4f} {np.mean(os_losses):>12.4f} {np.var(os_losses):>12.4f}", flush=True)
    print(f"{'Accuracy':<30} {np.mean(train_accs):>12.4f} {np.var(train_accs):>12.4f} {np.mean(test_accs):>12.4f} {np.var(test_accs):>12.4f}", flush=True)
    print(f"{'AUC':<30} {np.mean(train_aucs):>12.4f} {np.var(train_aucs):>12.4f} {np.mean(test_aucs):>12.4f} {np.var(test_aucs):>12.4f}", flush=True)
    print(f"{'Calibration Error (MAE)':<30} {np.mean(train_cals):>12.4f} {np.var(train_cals):>12.4f} {np.mean(test_cals):>12.4f} {np.var(test_cals):>12.4f}", flush=True)

    return is_risk, os_risk, is_bp, os_bp


def run_gusto_two_layer_nn_model(B, n, X_test, y_test, X_val, y_val, threshold, condition,
                                  X_train, y_train, h=10, h2=10,
                                  weight_decay=0.0, epochs=1000, optimization="SGD",
                                  lr=1e-3, patience=100, min_delta=1e-4, **kwargs):

    print('Running Two-Layer Neural Network Model on GUSTO data', flush=True)
    print(f"Hidden Units: h1={h}, h2={h2} | Optimization: {optimization} | Weight Decay: {weight_decay}", flush=True)
    print("Learning rate:", lr, flush=True)
    print("Training Size:", n, flush=True)
    print("Validation Size:", len(X_val), flush=True)
    print("Patience:", patience, flush=True)

    is_risk, os_risk, is_bp, os_bp = [], [], [], []
    is_losses, os_losses = [], []

    X_train_original = _to_numpy(X_train)
    y_train_original = _to_numpy(y_train)
    X_test_np  = np.asarray(X_test, dtype=np.float32)
    y_test_np  = np.asarray(y_test, dtype=np.float32)
    X_val_np   = np.asarray(X_val,  dtype=np.float32)
    y_val_np   = np.asarray(y_val,  dtype=np.float32)

    for i in range(B):

        if condition == 'Resampled':
            seed_data_model = i
            seed_opt_model  = i
            _, idx = train_test_split(
                np.arange(len(X_train_original)),
                test_size=n,
                stratify=y_train_original,
                random_state=seed_data_model
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]
        elif condition == 'Fixed':
            seed_opt_model = i
            X_train_np = X_train_original.copy()
            y_train_np = y_train_original.copy()
        elif condition == 'Both':
            seed_data_model = i
            seed_opt_model  = i
            idx = np.random.RandomState(seed_data_model).choice(
                len(X_train_original), size=n, replace=False
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]
        else:
            raise ValueError(f"Unknown condition: {condition}")

        if i % 10 == 0:
            print(f"Run {i}/{B}", flush=True)

        torch.manual_seed(seed_opt_model)
        np.random.seed(seed_opt_model)

        X_train_tensor = torch.from_numpy(X_train_np)
        y_train_tensor = torch.from_numpy(y_train_np).view(-1, 1)
        X_test_tensor  = torch.from_numpy(X_test_np)
        y_test_tensor  = torch.from_numpy(y_test_np).view(-1, 1)
        X_val_tensor   = torch.from_numpy(X_val_np)
        y_val_tensor   = torch.from_numpy(y_val_np).view(-1, 1)

        input_dim = X_train_np.shape[1]
        if i == 0:
            total_params = sum(
                p.numel() for p in Two_Layer_NN(input_dim, h1=h, h2=h2).parameters()
            )
            print(f"  input_dim={input_dim} | h1={h} | h2={h2} | total_params={total_params} | gamma={total_params/len(X_train_np):.3f}", flush=True)

        model   = Two_Layer_NN(input_dim=input_dim, h1=h, h2=h2, seed_opt=seed_opt_model)
        loss_fn = torch.nn.BCEWithLogitsLoss()

        if optimization == "SGD":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimization == "Adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimization: {optimization}")

        best_val, best_state, wait = float("inf"), None, 0
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss_fn(model(X_train_tensor), y_train_tensor).backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_val_tensor), y_val_tensor).item()
            model.train()

            if val_loss < best_val - min_delta:
                best_val, best_state, wait = val_loss, model.state_dict(), 0
            else:
                wait += 1
                if wait >= patience:
                    if i < 10:
                        print(f"  Early stopping at epoch {epoch+1} | Best Val Loss: {best_val:.4f}", flush=True)
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            is_probs  = torch.sigmoid(model(X_train_tensor)).squeeze(1).cpu().numpy()
            oos_probs = torch.sigmoid(model(X_test_tensor)).squeeze(1).cpu().numpy()
            val_probs = torch.sigmoid(model(X_val_tensor)).squeeze(1).cpu().numpy()
            is_loss   = loss_fn(model(X_train_tensor), y_train_tensor).item()
            os_loss   = loss_fn(model(X_test_tensor),  y_test_tensor).item()

        is_risk.append(is_probs);  os_risk.append(oos_probs)
        is_bp.append((is_probs  >= threshold).astype(int))
        os_bp.append((oos_probs >= threshold).astype(int))
        is_losses.append(is_loss); os_losses.append(os_loss)

    train_accs = [np.mean(bp == y_train_np) for bp in is_bp]
    test_accs  = [np.mean(bp == y_test_np)  for bp in os_bp]
    train_aucs = [roc_auc_score(y_train_np, r) for r in is_risk]
    test_aucs  = [roc_auc_score(y_test_np,  r) for r in os_risk]
    train_cals = [calibration_error(y_train_np, r) for r in is_risk]
    test_cals  = [calibration_error(y_test_np,  r) for r in os_risk]

    print(f"\n{'Metric':<30} {'Train Mean':>12} {'Train Var':>12} {'Test Mean':>12} {'Test Var':>12}", flush=True)
    print("-" * 80, flush=True)
    print(f"{'Log Loss':<30} {np.mean(is_losses):>12.4f} {np.var(is_losses):>12.4f} {np.mean(os_losses):>12.4f} {np.var(os_losses):>12.4f}", flush=True)
    print(f"{'Accuracy':<30} {np.mean(train_accs):>12.4f} {np.var(train_accs):>12.4f} {np.mean(test_accs):>12.4f} {np.var(test_accs):>12.4f}", flush=True)
    print(f"{'AUC':<30} {np.mean(train_aucs):>12.4f} {np.var(train_aucs):>12.4f} {np.mean(test_aucs):>12.4f} {np.var(test_aucs):>12.4f}", flush=True)
    print(f"{'Calibration Error (MAE)':<30} {np.mean(train_cals):>12.4f} {np.var(train_cals):>12.4f} {np.mean(test_cals):>12.4f} {np.var(test_cals):>12.4f}", flush=True)

    return is_risk, os_risk, is_bp, os_bp


def run_gusto_random_forest_model(B, n, X_test, y_test, X_val, y_val, threshold, condition,
                                   X_train, y_train,
                                   n_estimators=100, max_depth=None, max_features=None,
                                   min_samples_leaf=1, max_leaf_nodes=None, **kwargs):

    print('Running Random Forest Model on GUSTO data', flush=True)
    print(f"n_estimators={n_estimators} | max_depth={max_depth} | max_features={max_features} | max_leaf_nodes={max_leaf_nodes}", flush=True)
    is_risk, os_risk, is_bp, os_bp = [], [], [], []
    is_losses, os_losses = [], []

    X_train_original = _to_numpy(X_train)
    y_train_original = _to_numpy(y_train)
    X_test_np = np.asarray(X_test, dtype=np.float32)
    y_test_np = np.asarray(y_test, dtype=np.float32)

    bce = torch.nn.BCELoss()

    for i in range(B):

        if condition == 'Resampled':
            seed_data_model = i
            seed_opt_model  = 1
            _, idx = train_test_split(
                np.arange(len(X_train_original)),
                test_size=n,
                stratify=y_train_original,
                random_state=seed_data_model
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]
        elif condition == 'Fixed':
            seed_opt_model = i
            X_train_np = X_train_original.copy()
            y_train_np = y_train_original.copy()
        elif condition == 'Both':
            seed_data_model = i
            seed_opt_model  = i
            idx = np.random.RandomState(seed_data_model).choice(
                len(X_train_original), size=n, replace=False
            )
            X_train_np = X_train_original[idx]
            y_train_np = y_train_original[idx]
        else:
            raise ValueError(f"Unknown condition: {condition}")

        if i % 10 == 0:
            print(f"Run {i}/{B}", flush=True)

        np.random.seed(seed_opt_model)

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_leaf_nodes=max_leaf_nodes,
            random_state=seed_opt_model,
            n_jobs = -1,
        )
        model.fit(X_train_np, y_train_np)

        is_probs  = model.predict_proba(X_train_np)[:, 1]
        oos_probs = model.predict_proba(X_test_np)[:, 1]

        is_loss  = bce(torch.tensor(is_probs,  dtype=torch.float32).unsqueeze(1),
                       torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)).item()
        os_loss  = bce(torch.tensor(oos_probs, dtype=torch.float32).unsqueeze(1),
                       torch.tensor(y_test_np,  dtype=torch.float32).unsqueeze(1)).item()

        is_risk.append(is_probs);  os_risk.append(oos_probs)
        is_bp.append((is_probs  >= threshold).astype(int))
        os_bp.append((oos_probs >= threshold).astype(int))
        is_losses.append(is_loss); os_losses.append(os_loss)

    train_accs = [np.mean(bp == y_train_np) for bp in is_bp]
    test_accs  = [np.mean(bp == y_test_np)  for bp in os_bp]
    train_aucs = [roc_auc_score(y_train_np, r) for r in is_risk]
    test_aucs  = [roc_auc_score(y_test_np,  r) for r in os_risk]
    train_cals = [calibration_error(y_train_np, r) for r in is_risk]
    test_cals  = [calibration_error(y_test_np,  r) for r in os_risk]

    print(f"\n{'Metric':<30} {'Train Mean':>12} {'Train Var':>12} {'Test Mean':>12} {'Test Var':>12}", flush=True)
    print("-" * 80, flush=True)
    print(f"{'Log Loss':<30} {np.mean(is_losses):>12.4f} {np.var(is_losses):>12.4f} {np.mean(os_losses):>12.4f} {np.var(os_losses):>12.4f}", flush=True)
    print(f"{'Accuracy':<30} {np.mean(train_accs):>12.4f} {np.var(train_accs):>12.4f} {np.mean(test_accs):>12.4f} {np.var(test_accs):>12.4f}", flush=True)
    print(f"{'AUC':<30} {np.mean(train_aucs):>12.4f} {np.var(train_aucs):>12.4f} {np.mean(test_aucs):>12.4f} {np.var(test_aucs):>12.4f}", flush=True)
    print(f"{'Calibration Error (MAE)':<30} {np.mean(train_cals):>12.4f} {np.var(train_cals):>12.4f} {np.mean(test_cals):>12.4f} {np.var(test_cals):>12.4f}", flush=True)

    return is_risk, os_risk, is_bp, os_bp