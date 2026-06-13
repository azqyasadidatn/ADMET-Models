"""
================================================================================
TRAIN_BINDING_MLP.PY: BINDING AFFINITY — MLP (NEURAL NETWORK) MODEL
================================================================================
Purpose: Train MLP regression model on BACE dataset to predict
binding affinity (pIC50) using Morgan Fingerprint features.

Dataset   : BACE (pIC50 — continuous regression target)
Features  : Morgan Fingerprint 2048-bit (ECFP4, radius=2)
Task type : Regression
Output    : BA_MLP.pkl saved to model/

Why MLP for Binding Affinity?
- Captures non-linear molecular interactions better than tree models
- Multiple hidden layers learn hierarchical chemical features
- Expected HASIL TERBAIK for this task

Author: GEMASTIK25 Pipeline
================================================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from scipy.stats import pearsonr
import joblib
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROCESSED_DIR    = r"D:\KAMPUS\gemastik25\Data\Processed"
MODEL_OUTPUT_DIR = r"D:\KAMPUS\gemastik25\model"
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

DATASET_FOLDER = "bace"
TARGET_COL     = "pIC50"
MODEL_NAME     = "BA_MLP"

# ============================================================================
# FEATURE EXTRACTION: MORGAN FINGERPRINT 2048-bit
# ============================================================================

def extract_features(df, target_col):
    """
    Extract Morgan fingerprint features from SMILES strings.
    - Drop NaN only for target_col (local handling)
    - Morgan FP radius=2, nBits=2048
    - Returns X as float32 array (MLP needs float, not int8)
    """
    df_clean = df.dropna(subset=[target_col]).copy()

    if df_clean.empty:
        raise ValueError(f"No valid samples after dropping NaN for {target_col}")

    smiles_col = 'smiles' if 'smiles' in df_clean.columns else 'mol'
    if smiles_col not in df_clean.columns:
        raise ValueError("Neither 'smiles' nor 'mol' column found in dataset")

    X_list, y_list = [], []

    for idx, row in df_clean.iterrows():
        try:
            mol = Chem.MolFromSmiles(str(row[smiles_col]))
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                arr = np.zeros((2048,), dtype=np.int8)
                Chem.DataStructs.ConvertToNumpyArray(fp, arr)
                X_list.append(arr)
                y_list.append(row[target_col])
        except Exception:
            continue

    if not X_list:
        raise ValueError(f"No valid molecular structures found for {target_col}")

    # NOTE: MLP needs float32, not int8 — convert here
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


# ============================================================================
# TRAINING
# ============================================================================

def train_model(X_train, y_train, X_valid, y_valid):
    """
    Train MLP regression model with:
    - StandardScaler normalization (CRITICAL for MLP — neural nets need scaled input)
    - Pipeline: Scaler → MLPRegressor
    - RandomizedSearchCV (20 iter, 5-fold KFold)
    - Final model retrained on train+valid combined

    Why StandardScaler?
    Morgan FP values are 0/1 binary, but MLP gradient descent is
    sensitive to input scale. Scaling ensures stable training.
    """

    print(f"\n  Train samples : {len(X_train)}")
    print(f"  Valid samples : {len(X_valid)}")

    # Pipeline: scale first, then MLP
    # This is critical — MLP without scaling converges poorly
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(
            random_state=42,
            max_iter=500,
            early_stopping=True,    # built-in early stopping
            validation_fraction=0.1,
            n_iter_no_change=20,
            verbose=False
        ))
    ])

    cv_splitter = KFold(n_splits=5, shuffle=True, random_state=42)

    # MLP architecture search
    param_grid = {
        'mlp__hidden_layer_sizes': [
            (512, 256),
            (1024, 512, 256),
            (512, 256, 128),
            (256, 128),
            (1024, 512),
        ],
        'mlp__activation'    : ['relu', 'tanh'],
        'mlp__learning_rate_init': [0.001, 0.0005, 0.0001],
        'mlp__alpha'         : [0.0001, 0.001, 0.01],   # L2 regularization
        'mlp__batch_size'    : [32, 64, 128],
    }

    print(f"\n  Running RandomizedSearchCV (n_iter=20, cv=5)...")
    print(f"  Note: MLP training may take longer than XGBoost/RF")

    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=20,
        cv=cv_splitter,
        n_jobs=-1,
        verbose=1,
        random_state=42,
        scoring='neg_mean_squared_error'
    )

    random_search.fit(X_train, y_train)

    best_params = random_search.best_params_
    best_score  = random_search.best_score_

    print(f"\n  ✓ RandomizedSearchCV Complete!")
    print(f"    Best params   : {best_params}")
    print(f"    Best CV score : {best_score:.6f}  (neg_MSE)")

    # -------------------------------------------------------------------------
    # Final model: retrain on train + valid combined
    # Use best params from search
    # -------------------------------------------------------------------------
    print(f"\n  Training final model on train + valid combined...")

    X_final = np.vstack([X_train, X_valid])
    y_final = np.concatenate([y_train, y_valid])

    # Extract MLP params (remove 'mlp__' prefix for direct MLPRegressor)
    mlp_params = {
        k.replace('mlp__', ''): v
        for k, v in best_params.items()
        if k.startswith('mlp__')
    }

    final_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(
            **mlp_params,
            random_state=42,
            max_iter=1000,          # more iterations for final training
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            verbose=False
        ))
    ])

    final_pipeline.fit(X_final, y_final)
    print(f"    ✓ Final model trained on {len(X_final)} samples")

    return final_pipeline, best_params, best_score


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate(model, X, y, split_name):
    """
    Evaluate sklearn Pipeline (Scaler+MLP) model.
    Pipeline.predict() accepts raw numpy — scaler handles normalization internally.
    """
    y_pred = model.predict(X)

    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae  = mean_absolute_error(y, y_pred)
    r2   = r2_score(y, y_pred)
    r, p = pearsonr(y, y_pred)

    print(f"\n  [{split_name}] RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f} | Pearson R: {r:.4f}")
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'pearson_r': r, 'pearson_p': p}


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*70)
    print(f"  🧠 BINDING AFFINITY — MLP TRAINING")
    print(f"  Dataset : BACE (pIC50)")
    print(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    try:
        train_path = os.path.join(PROCESSED_DIR, DATASET_FOLDER, "train.csv")
        valid_path = os.path.join(PROCESSED_DIR, DATASET_FOLDER, "valid.csv")
        test_path  = os.path.join(PROCESSED_DIR, DATASET_FOLDER, "test.csv")

        for fpath in [train_path, valid_path, test_path]:
            if not os.path.exists(fpath):
                raise FileNotFoundError(f"Missing file: {fpath}")

        print("\n  Loading datasets...")
        df_train = pd.read_csv(train_path)
        df_valid = pd.read_csv(valid_path)
        df_test  = pd.read_csv(test_path)

        print("  Extracting Morgan Fingerprints...")
        X_train, y_train = extract_features(df_train, TARGET_COL)
        X_valid, y_valid = extract_features(df_valid, TARGET_COL)
        X_test,  y_test  = extract_features(df_test,  TARGET_COL)

        print(f"  Train={X_train.shape}, Valid={X_valid.shape}, Test={X_test.shape}")

        # Train
        best_model, best_params, best_score = train_model(
            X_train, y_train, X_valid, y_valid
        )

        # Evaluate
        print("\n" + "-"*70)
        print("  EVALUATION RESULTS")
        print("-"*70)
        train_metrics = evaluate(best_model, X_train, y_train, "TRAIN")
        valid_metrics = evaluate(best_model, X_valid, y_valid, "VALID")
        test_metrics  = evaluate(best_model, X_test,  y_test,  "TEST ")

        # Overfitting check
        r2_gap = abs(train_metrics['r2'] - test_metrics['r2'])
        print(f"\n  Overfitting Gap (R²): {r2_gap:.4f} {'⚠️ HIGH' if r2_gap > 0.1 else '✓ OK'}")

        # Save model (Pipeline object — scaler + MLP together)
        output_path = os.path.join(MODEL_OUTPUT_DIR, f"{MODEL_NAME}.pkl")
        joblib.dump(best_model, output_path)
        print(f"\n  ✓ Model saved: {output_path}")
        print(f"  Note: Saved as Pipeline (StandardScaler + MLPRegressor)")

    except Exception as e:
        print(f"\n  ✗ ERROR: {str(e)}")
        raise

    print("\n" + "="*70)
    print(f"  ✅ MLP Binding Affinity Training Complete")
    print(f"  Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)


if __name__ == "__main__":
    main()
