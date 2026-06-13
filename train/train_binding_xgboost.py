"""
================================================================================
TRAIN_BINDING_XGBOOST.PY: BINDING AFFINITY — XGBOOST MODEL
================================================================================
Purpose: Train XGBoost regression model on BACE dataset to predict
binding affinity (pIC50) using Morgan Fingerprint features.

Dataset   : BACE (pIC50 — continuous regression target)
Features  : Morgan Fingerprint 2048-bit (ECFP4, radius=2)
Task type : Regression
Output    : BA_XGBoost.pkl saved to model/

Author: GEMASTIK25 Pipeline
================================================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, KFold
from scipy.stats import pearsonr
import joblib
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROCESSED_DIR = r"D:\KAMPUS\gemastik25\Data\Processed"
MODEL_OUTPUT_DIR = r"D:\KAMPUS\gemastik25\model"
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

DATASET_FOLDER = "bace"
TARGET_COL     = "pIC50"
MODEL_NAME     = "BA_XGBoost"

# ============================================================================
# FEATURE EXTRACTION: MORGAN FINGERPRINT 2048-bit
# ============================================================================

def extract_features(df, target_col):
    """
    Extract Morgan fingerprint features from SMILES strings.
    - Drop NaN only for target_col (local handling)
    - Morgan FP radius=2, nBits=2048
    - Returns X as int8 array (memory efficient)
    """
    df_clean = df.dropna(subset=[target_col]).copy()

    if df_clean.empty:
        raise ValueError(f"No valid samples after dropping NaN for {target_col}")

    # Detect SMILES column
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

    return np.array(X_list, dtype=np.int8), np.array(y_list, dtype=np.float32)


# ============================================================================
# TRAINING
# ============================================================================

def train_model(X_train, y_train, X_valid, y_valid):
    """
    Train XGBoost regression model with:
    - RandomizedSearchCV (20 iter, 5-fold KFold)
    - Early stopping on validation set via xgb.train()
    """

    print(f"\n  Train samples : {len(X_train)}")
    print(f"  Valid samples : {len(X_valid)}")

    # Base model for RandomizedSearchCV
    base_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        eval_metric='rmse',
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )

    cv_splitter = KFold(n_splits=5, shuffle=True, random_state=42)

    param_grid = {
        'n_estimators'     : [100, 300, 500],
        'max_depth'        : [3, 4, 5],
        'learning_rate'    : [0.01, 0.05, 0.1],
        'subsample'        : [0.6, 0.8, 1.0],
        'colsample_bytree' : [0.6, 0.8],
        'reg_alpha'        : [0, 0.1, 1.0],
        'min_child_weight' : [3, 5, 10],
    }

    print(f"\n  Running RandomizedSearchCV (n_iter=20, cv=5)...")

    random_search = RandomizedSearchCV(
        estimator=base_model,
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
    print(f"    Best params    : {best_params}")
    print(f"    Best CV score  : {best_score:.6f}  (neg_MSE)")

    # -------------------------------------------------------------------------
    # Final training with early stopping using xgb.train() (native Booster)
    # -------------------------------------------------------------------------
    print(f"\n  Training final model with early stopping...")

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dvalid = xgb.DMatrix(X_valid, label=y_valid)

    xgb_params = {k: v for k, v in best_params.items() if k != 'n_estimators'}
    n_estimators = best_params['n_estimators']

    xgb_params['objective']   = 'reg:squarederror'
    xgb_params['eval_metric'] = 'rmse'
    xgb_params['seed']        = 42

    best_model = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=n_estimators,
        evals=[(dvalid, 'validation')],
        early_stopping_rounds=20,
        verbose_eval=False
    )

    print(f"    ✓ Best iteration: {best_model.best_iteration}")

    return best_model, best_params, best_score


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate(model, X, y, split_name):
    """Evaluate Booster model — requires DMatrix input."""
    y_pred = model.predict(xgb.DMatrix(X))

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
    print(f"  🚀 BINDING AFFINITY — XGBOOST TRAINING")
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

        # Save model
        output_path = os.path.join(MODEL_OUTPUT_DIR, f"{MODEL_NAME}.pkl")
        joblib.dump(best_model, output_path)
        print(f"\n  ✓ Model saved: {output_path}")

    except Exception as e:
        print(f"\n  ✗ ERROR: {str(e)}")
        raise

    print("\n" + "="*70)
    print(f"  ✅ XGBoost Binding Affinity Training Complete")
    print(f"  Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)


if __name__ == "__main__":
    main()
