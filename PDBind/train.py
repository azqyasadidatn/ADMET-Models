"""
Binding Affinity Model Training
Mendukung: XGBoost, Random Forest, MLP
"""

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# FIX: TorchWrapper di top-level agar bisa di-pickle
# ══════════════════════════════════════════════════════════════════════════════

class TorchWrapper:
    """Wrapper PyTorch model agar kompatibel dengan sklearn API."""
    def __init__(self, state_dict, in_dim, device="cpu"):
        self.state_dict = state_dict
        self.in_dim = in_dim
        self.device = device

    def _build_model(self):
        import torch.nn as nn
        net = nn.Sequential(
            nn.Linear(self.in_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 256),         nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128),         nn.GELU(),
            nn.Linear(128, 1),
        )
        net.load_state_dict(self.state_dict)
        return net.eval()

    def predict(self, X):
        import torch
        net = self._build_model().to(self.device)
        with torch.no_grad():
            xt = torch.tensor(X, dtype=torch.float32).to(self.device)
            return net(xt).squeeze(-1).cpu().numpy()


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def load_xy(csv_path: str):
    df = pd.read_csv(csv_path)
    meta_cols = [c for c in ["pdb_id", "sequence", "smiles", "affinity"] if c in df.columns]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    X = df[feat_cols].values.astype(np.float32)
    y = df["affinity"].values.astype(np.float32) if "affinity" in df.columns else None
    return X, y, df.get("pdb_id", pd.Series()).values


def impute_nan(X):
    col_mean = np.nanmean(X, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(col_mean, np.where(nan_mask)[1])
    return X


def print_metrics(name: str, y_true, y_pred):
    # Pastikan tidak ada NaN/Inf di prediksi
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    if mask.sum() < 2:
        log.warning(f"  [{name}] Tidak cukup sampel valid untuk metrik.")
        return {}
    y_true, y_pred = y_true[mask], y_pred[mask]

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    pcc  = pearsonr(y_true, y_pred)[0]
    scc  = spearmanr(y_true, y_pred)[0]
    log.info(
        f"  [{name:>20}]  RMSE={rmse:.3f}  MAE={mae:.3f}  "
        f"R²={r2:.3f}  PCC={pcc:.3f}  SCC={scc:.3f}"
    )
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2, "pcc": pcc, "scc": scc}


# ══════════════════════════════════════════════════════════════════════════════
# XGBOOST
# ══════════════════════════════════════════════════════════════════════════════

def train_xgboost(X_train, y_train, X_valid=None, y_valid=None):
    try:
        import xgboost as xgb
    except ImportError:
        log.error("XGBoost tidak tersedia. pip install xgboost")
        return None

    eval_set = [(X_valid, y_valid)] if X_valid is not None else []
    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=4,           # lebih kecil → less overfit
        learning_rate=0.03,
        subsample=0.7,
        colsample_bytree=0.5,
        reg_alpha=1.0,         # regularisasi lebih kuat
        reg_lambda=5.0,
        min_child_weight=5,    # tambahan anti-overfit
        early_stopping_rounds=30 if eval_set else None,
        eval_metric="rmse",
        verbosity=0,
        random_state=42,
    )
    model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
    log.info(f"  XGBoost: best_iteration={getattr(model, 'best_iteration', 'N/A')}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# RANDOM FOREST
# ══════════════════════════════════════════════════════════════════════════════

def train_rf(X_train, y_train):
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,          # batasi kedalaman → less overfit
        min_samples_leaf=4,    # naikkan → less overfit
        max_features=0.3,      # kurangi fitur per split
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# MLP
# ══════════════════════════════════════════════════════════════════════════════

def train_mlp_torch(X_train, y_train, X_valid=None, y_valid=None, device="cpu"):
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        log.warning("PyTorch tidak tersedia, fallback ke sklearn MLP.")
        return train_mlp_sklearn(X_train, y_train)

    in_dim = X_train.shape[1]

    def build_net():
        return nn.Sequential(
            nn.Linear(in_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.GELU(),
            nn.Linear(128, 1),
        )

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=32, shuffle=True)

    net     = build_net().to(device)
    opt     = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    patience_cnt  = 0
    best_state    = None

    for epoch in range(300):
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(net(xb).squeeze(-1), yb).backward()
            opt.step()

        if X_valid is not None:
            net.eval()
            with torch.no_grad():
                xv = torch.tensor(X_valid, dtype=torch.float32).to(device)
                yv = torch.tensor(y_valid, dtype=torch.float32).to(device)
                val_loss = loss_fn(net(xv).squeeze(-1), yv).item()
            sched.step(val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                patience_cnt  = 0
            else:
                patience_cnt += 1
            if patience_cnt >= 25:
                log.info(f"  MLP early stop @ epoch {epoch+1}, best_val_loss={best_val_loss:.4f}")
                break
        elif (epoch + 1) % 50 == 0:
            log.info(f"  MLP epoch {epoch+1}/300")

    state = best_state if best_state else {k: v.cpu() for k, v in net.state_dict().items()}
    return TorchWrapper(state, in_dim, device)


def train_mlp_sklearn(X_train, y_train):
    from sklearn.neural_network import MLPRegressor
    model = MLPRegressor(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        max_iter=500,
        learning_rate_init=1e-3,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_training(
    train_csv: str,
    valid_csv: str,
    test_csv:  str,
    model_choice: str = "all",
    output_dir: str  = "./output/models",
    device: str      = "cpu",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("Memuat data …")
    X_train, y_train, _ = load_xy(train_csv)
    X_valid, y_valid, _ = load_xy(valid_csv)
    X_test,  y_test,  _ = load_xy(test_csv)

    # Imputasi NaN
    X_train = impute_nan(X_train)
    X_valid = impute_nan(X_valid)
    X_test  = impute_nan(X_test)

    # Normalisasi
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_valid_s = scaler.transform(X_valid)
    X_test_s  = scaler.transform(X_test)

    pca = PCA(n_components=200, random_state=42)
    X_train_s = pca.fit_transform(X_train_s)
    X_valid_s = pca.transform(X_valid_s)
    X_test_s  = pca.transform(X_test_s)

    with open(output_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    log.info(f"Shape: train={X_train.shape}, valid={X_valid.shape}, test={X_test.shape}")

    results = []
    models_to_run = ["xgboost", "rf", "mlp"] if model_choice == "all" else [model_choice]

    for m in models_to_run:
        log.info(f"\n{'='*50}\nTraining: {m.upper()}\n{'='*50}")

        if m == "xgboost":
            mdl = train_xgboost(X_train, y_train, X_valid, y_valid)
            X_tr, X_va, X_te = X_train, X_valid, X_test
        elif m == "rf":
            mdl = train_rf(X_train, y_train)
            X_tr, X_va, X_te = X_train, X_valid, X_test
        elif m == "mlp":
            mdl = train_mlp_torch(X_train_s, y_train, X_valid_s, y_valid, device=device)
            X_tr, X_va, X_te = X_train_s, X_valid_s, X_test_s
        else:
            continue

        if mdl is None:
            continue

        for split_name, Xs, ys in [("train", X_tr, y_train), ("valid", X_va, y_valid), ("test", X_te, y_test)]:
            if ys is None:
                continue
            preds = mdl.predict(Xs)
            r = print_metrics(f"{m}/{split_name}", ys, preds)
            if r:
                results.append(r)

        mdl_path = output_dir / f"{m}_model.pkl"
        with open(mdl_path, "wb") as f:
            pickle.dump(mdl, f)
        log.info(f"  ✓ Model disimpan: {mdl_path}")

    if results:
        metrics_df = pd.DataFrame(results)
        metrics_path = output_dir / "metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        log.info(f"\n✓ Metrik disimpan: {metrics_path}")
        print("\n" + metrics_df.to_string(index=False))


def parse_args():
    p = argparse.ArgumentParser(description="Train Binding Affinity Models")
    p.add_argument("--train",      default="output/train_features.csv")
    p.add_argument("--valid",      default="output/valid_features.csv")
    p.add_argument("--test",       default="output/test_features.csv")
    p.add_argument("--model",      default="all", choices=["xgboost", "rf", "mlp", "all"])
    p.add_argument("--output_dir", default="./output/models")
    p.add_argument("--device",     default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        train_csv=args.train,
        valid_csv=args.valid,
        test_csv=args.test,
        model_choice=args.model,
        output_dir=args.output_dir,
        device=args.device,
    )
