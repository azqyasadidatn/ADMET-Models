"""
================================================================================
ANALISIS_BINDING.PY: BINDING AFFINITY — 3-MODEL COMPARISON ANALYSIS
================================================================================
Purpose: Load and evaluate 3 trained Binding Affinity models on BACE dataset,
then produce a side-by-side comparison to determine HASIL TERBAIK.

Models compared:
  1. XGBoost  (BA_XGBoost.pkl) — xgb.Booster  → needs DMatrix
  2. Random Forest (BA_RF.pkl) — sklearn RF    → needs raw numpy
  3. MLP      (BA_MLP.pkl)     — sklearn Pipeline (Scaler+MLP) → needs raw numpy

Metrics:
  - RMSE  : Root Mean Squared Error (lower = better)
  - MAE   : Mean Absolute Error     (lower = better)
  - R²    : Coefficient of determination (higher = better)
  - Pearson R : Linear correlation (higher = better)

Author: GEMASTIK25 Pipeline
================================================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import pearsonr
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROCESSED_DIR    = r"D:\KAMPUS\gemastik25\Data\Processed"
MODEL_OUTPUT_DIR = r"D:\KAMPUS\gemastik25\model"

DATASET_FOLDER = "bace"
TARGET_COL     = "pIC50"

# 3 models to compare: (display_name, pkl_filename, model_type)
BINDING_MODELS = {
    'XGBoost' : ('BA_XGBoost.pkl', 'xgboost'),
    'Random Forest' : ('BA_RF.pkl',      'sklearn'),
    'MLP'     : ('BA_MLP.pkl',      'sklearn'),
}

# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_features(df, target_col, as_float=False):
    """
    Extract Morgan fingerprint features from SMILES strings.

    Args:
        df        : DataFrame with SMILES and target column
        target_col: Name of target column
        as_float  : If True, return float32 (needed for MLP)
                    If False, return int8 (XGBoost, RF)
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

    dtype = np.float32 if as_float else np.int8
    return np.array(X_list, dtype=dtype), np.array(y_list, dtype=np.float32)


# ============================================================================
# EVALUATION — handles all 3 model types correctly
# ============================================================================

def predict(model, X, model_type):
    """
    Run prediction with correct input format per model type.

    XGBoost (xgb.Booster) → needs xgb.DMatrix
    sklearn (RF, MLP Pipeline) → needs raw numpy
    """
    if model_type == 'xgboost':
        return model.predict(xgb.DMatrix(X))
    else:
        return model.predict(X)


def evaluate_model(model, X_train, y_train, X_test, y_test, model_type, model_name):
    """
    Evaluate a single model on train and test sets.
    Returns a dict of all metrics.
    """
    # Predictions
    y_pred_train = predict(model, X_train, model_type)
    y_pred_test  = predict(model, X_test,  model_type)

    # Train metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    train_mae  = mean_absolute_error(y_train, y_pred_train)
    train_r2   = r2_score(y_train, y_pred_train)
    train_r, _ = pearsonr(y_train, y_pred_train)

    # Test metrics
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    test_mae  = mean_absolute_error(y_test, y_pred_test)
    test_r2   = r2_score(y_test, y_pred_test)
    test_r, test_p = pearsonr(y_test, y_pred_test)

    # Overfitting gap
    r2_gap   = abs(train_r2 - test_r2)
    rmse_gap = abs(train_rmse - test_rmse)

    return {
        'model_name'  : model_name,
        'model_type'  : model_type,
        # Train
        'train_rmse'  : train_rmse,
        'train_mae'   : train_mae,
        'train_r2'    : train_r2,
        'train_r'     : train_r,
        # Test
        'test_rmse'   : test_rmse,
        'test_mae'    : test_mae,
        'test_r2'     : test_r2,
        'test_r'      : test_r,
        'test_p'      : test_p,
        # Gaps
        'r2_gap'      : r2_gap,
        'rmse_gap'    : rmse_gap,
        'overfit_flag': r2_gap > 0.1,
    }


# ============================================================================
# COMPARISON REPORT
# ============================================================================

def print_comparison(results):
    """
    Print side-by-side comparison table and declare HASIL TERBAIK.
    """

    print("\n")
    print("="*90)
    print("  [COMPARISON] BINDING AFFINITY — 3 MODEL COMPARISON TABLE")
    print("="*90)

    # Header
    print(f"\n  {'Model':<20} {'Test RMSE':>10} {'Test MAE':>10} {'Test R²':>10} {'Pearson R':>10} {'Overfit':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for r in results:
        overfit_str = '⚠️ HIGH' if r['overfit_flag'] else '✓ OK'
        print(f"  {r['model_name']:<20} "
              f"{r['test_rmse']:>10.4f} "
              f"{r['test_mae']:>10.4f} "
              f"{r['test_r2']:>10.4f} "
              f"{r['test_r']:>10.4f} "
              f"{overfit_str:>10}")

    # -------------------------------------------------------------------------
    # Determine HASIL TERBAIK based on Test R² (higher = better)
    # -------------------------------------------------------------------------
    best = max(results, key=lambda x: x['test_r2'])
    worst_overfit = max(results, key=lambda x: x['r2_gap'])

    print(f"\n  {'='*88}")
    print(f"\n  🏆 HASIL TERBAIK  : {best['model_name']}")
    print(f"     Test R²        : {best['test_r2']:.4f}")
    print(f"     Test RMSE      : {best['test_rmse']:.4f}")
    print(f"     Pearson R      : {best['test_r']:.4f}")

    print(f"\n  ⚠️  Most Overfit   : {worst_overfit['model_name']} (R² gap = {worst_overfit['r2_gap']:.4f})")

    # Ranking
    ranked = sorted(results, key=lambda x: x['test_r2'], reverse=True)
    print(f"\n  📊 RANKING (by Test R²):")
    for i, r in enumerate(ranked, 1):
        print(f"     {i}. {r['model_name']:<20} R²={r['test_r2']:.4f}  RMSE={r['test_rmse']:.4f}")


def print_detailed_report(results):
    """Print detailed per-model train vs test breakdown."""

    print("\n")
    print("="*90)
    print("  [DETAIL] PER-MODEL TRAIN vs TEST BREAKDOWN")
    print("="*90)

    for r in results:
        print(f"\n  {'─'*60}")
        print(f"  Model : {r['model_name']}")
        print(f"  {'─'*60}")
        print(f"  {'Metric':<12} {'Train':>10} {'Test':>10} {'Gap':>10}")
        print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10}")
        print(f"  {'RMSE':<12} {r['train_rmse']:>10.4f} {r['test_rmse']:>10.4f} {r['rmse_gap']:>10.4f}")
        print(f"  {'MAE':<12} {r['train_mae']:>10.4f} {r['test_mae']:>10.4f} {'—':>10}")
        print(f"  {'R²':<12} {r['train_r2']:>10.4f} {r['test_r2']:>10.4f} {r['r2_gap']:>10.4f}")
        print(f"  {'Pearson R':<12} {r['train_r']:>10.4f} {r['test_r']:>10.4f} {'—':>10}")
        print(f"  Overfitting : {'⚠️  HIGH — R² gap > 0.10' if r['overfit_flag'] else '✓ OK — R² gap ≤ 0.10'}")
        print(f"  p-value     : {r['test_p']:.2e}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*90)
    print("  [INFO] BINDING AFFINITY — 3-MODEL COMPARISON ANALYSIS")
    print(f"  Dataset : BACE (pIC50)")
    print(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*90)

    # Load data once — reuse for all 3 models
    print("\n  Loading BACE dataset...")
    train_path = os.path.join(PROCESSED_DIR, DATASET_FOLDER, "train.csv")
    test_path  = os.path.join(PROCESSED_DIR, DATASET_FOLDER, "test.csv")

    for fpath in [train_path, test_path]:
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing file: {fpath}")

    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)

    # Extract features in both formats (int8 for XGB/RF, float32 for MLP)
    print("  Extracting features...")
    X_train_int, y_train = extract_features(df_train, TARGET_COL, as_float=False)
    X_test_int,  y_test  = extract_features(df_test,  TARGET_COL, as_float=False)
    X_train_flt, _       = extract_features(df_train, TARGET_COL, as_float=True)
    X_test_flt,  _       = extract_features(df_test,  TARGET_COL, as_float=True)

    print(f"  Train={X_train_int.shape}, Test={X_test_int.shape}")

    # -------------------------------------------------------------------------
    # Evaluate all 3 models
    # -------------------------------------------------------------------------
    results      = []
    failed_models = []

    for display_name, (pkl_file, model_type) in BINDING_MODELS.items():
        print(f"\n  Processing: {display_name}...")

        try:
            model_path = os.path.join(MODEL_OUTPUT_DIR, pkl_file)
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")

            model = joblib.load(model_path)
            print(f"    [OK] Loaded: {type(model).__name__}")

            # MLP needs float32, XGBoost and RF use int8
            if model_type == 'sklearn' and 'MLP' in display_name:
                X_tr, X_te = X_train_flt, X_test_flt
            else:
                X_tr, X_te = X_train_int, X_test_int

            metrics = evaluate_model(
                model, X_tr, y_train, X_te, y_test,
                model_type, display_name
            )

            results.append(metrics)
            print(f"    [OK] Test R²={metrics['test_r2']:.4f}, RMSE={metrics['test_rmse']:.4f}")

        except Exception as e:
            print(f"    [ERROR] {display_name}: {str(e)}")
            failed_models.append((display_name, str(e)))
            continue

    # -------------------------------------------------------------------------
    # Reports
    # -------------------------------------------------------------------------
    if results:
        print_detailed_report(results)
        print_comparison(results)

    # Final status
    print("\n")
    print("="*90)
    print(f"  [DONE] Analysis Complete: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Models evaluated : {len(results)}/3")
    if failed_models:
        print(f"  Failed:")
        for name, err in failed_models:
            print(f"    - {name}: {err}")
    print("="*90)


if __name__ == "__main__":
    main()