"""
================================================================================
ANALISIS_PERFORMA.PY: COMPREHENSIVE PERFORMANCE EVALUATION SUITE
================================================================================
Purpose: Load trained XGBoost models and conduct thorough performance analysis
using task-specific metrics:
  - Classification (7 models): Confusion Matrix, ROC-AUC, F1-Score, Precision, Recall
  - Regression (2 models): RMSE, MAE, R², Pearson Correlation

Strategy:
- Load all 9 pre-trained models from Data/model/
- Compute validation metrics on test sets
- Overfitting Gap Analysis: Compare train vs test performance
- Generate detailed performance report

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
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score,
    precision_score, recall_score, accuracy_score,
    r2_score, mean_absolute_error, mean_squared_error
)
from scipy.stats import pearsonr
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROCESSED_DIR = r"D:\KAMPUS\gemastik25\Data\Processed"
MODEL_OUTPUT_DIR = r"D:\KAMPUS\gemastik25\model"

# Define 9 ADMET tasks
ADMET_TASKS = {
    'XGB_BBBP': ('BBBP', 'p_np', 'classification'),
    'XGB_ClinTox': ('clintox', 'FDA_APPROVED', 'classification'),
    'XGB_Tox21_NR_AR': ('tox21', 'NR-AR', 'classification'),
    'XGB_Tox21_NR_ER': ('tox21', 'NR-ER', 'classification'),
    'XGB_Tox21_NR_AhR': ('tox21', 'NR-AhR', 'classification'),
    'XGB_Tox21_SR_HSE': ('tox21', 'SR-HSE', 'classification'),
    'XGB_Tox21_SR_MMP': ('tox21', 'SR-MMP', 'classification'),
    'XGB_ESOL': ('delaney-processed', 'measured log solubility in mols per litre', 'regression'),
    'XGB_Lipophilicity': ('Lipophilicity', 'exp', 'regression')
}

# ============================================================================
# FEATURE EXTRACTION (SAME AS TRAINING PIPELINE)
# ============================================================================

def extract_features(df, target_col):
    """Extract Morgan fingerprint features from SMILES strings. FIXED: ConvertToNumpyArray"""
    df_clean = df.dropna(subset=[target_col]).copy()
    
    if df_clean.empty:
        raise ValueError(f"No valid samples after dropping NaN for {target_col}")
    
    # Detect SMILES column
    smiles_col = 'smiles' if 'smiles' in df_clean.columns else 'mol'
    if smiles_col not in df_clean.columns:
        raise ValueError(f"Neither 'smiles' nor 'mol' column found")
    
    X_list, y_list = [], []
    
    for idx, row in df_clean.iterrows():
        try:
            mol = Chem.MolFromSmiles(str(row[smiles_col]))
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                # FIXED: Use ConvertToNumpyArray instead of np.frombuffer
                arr = np.zeros((2048,), dtype=np.int8)
                Chem.DataStructs.ConvertToNumpyArray(fp, arr)
                X_list.append(arr)
                y_list.append(row[target_col])
        except Exception as e:
            continue
    
    if not X_list:
        raise ValueError(f"No valid molecular structures found")
    
    return np.array(X_list, dtype=np.int8), np.array(y_list)


# ============================================================================
# CLASSIFICATION EVALUATION
# ============================================================================

def evaluate_classification(model, X_train, y_train, X_test, y_test, model_name):
    """
    Evaluate classification model with comprehensive metrics.
    FIXED: xgb.Booster.predict() accepts raw numpy arrays, NOT DMatrix
    """
    metrics = {'model_name': model_name}
    
    # Booster.predict() takes raw numpy arrays, NOT DMatrix
    y_pred_train_proba = model.predict(xgb.DMatrix(X_train))
    y_pred_train = (y_pred_train_proba > 0.5).astype(int)
    
    y_pred_test_proba = model.predict(xgb.DMatrix(X_test))
    y_pred_test = (y_pred_test_proba > 0.5).astype(int)
    
    # Train metrics
    metrics['train_roc_auc'] = roc_auc_score(y_train, y_pred_train_proba)
    metrics['train_f1'] = f1_score(y_train, y_pred_train)
    metrics['train_accuracy'] = accuracy_score(y_train, y_pred_train)
    metrics['train_precision'] = precision_score(y_train, y_pred_train, zero_division=0)
    metrics['train_recall'] = recall_score(y_train, y_pred_train, zero_division=0)
    
    # Test metrics
    metrics['test_roc_auc'] = roc_auc_score(y_test, y_pred_test_proba)
    metrics['test_f1'] = f1_score(y_test, y_pred_test)
    metrics['test_accuracy'] = accuracy_score(y_test, y_pred_test)
    metrics['test_precision'] = precision_score(y_test, y_pred_test, zero_division=0)
    metrics['test_recall'] = recall_score(y_test, y_pred_test, zero_division=0)
    
    # Overfitting gap (tolerance <= 0.05)
    metrics['auc_gap'] = abs(metrics['train_roc_auc'] - metrics['test_roc_auc'])
    metrics['f1_gap'] = abs(metrics['train_f1'] - metrics['test_f1'])
    metrics['overfitting_flag'] = metrics['auc_gap'] > 0.05
    
    # Confusion matrix
    metrics['confusion_matrix_test'] = confusion_matrix(y_test, y_pred_test)
    
    return metrics


# ============================================================================
# REGRESSION EVALUATION
# ============================================================================

def evaluate_regression(model, X_train, y_train, X_test, y_test, model_name):
    """
    Evaluate regression model with comprehensive metrics.
    FIXED: xgb.Booster.predict() accepts raw numpy arrays, NOT DMatrix
    """
    metrics = {'model_name': model_name}
    
    # Booster.predict() takes raw numpy arrays, NOT DMatrix
    y_pred_train = model.predict(xgb.DMatrix(X_train))
    y_pred_test = model.predict(xgb.DMatrix(X_test))
    
    # Train metrics
    metrics['train_rmse'] = np.sqrt(mean_squared_error(y_train, y_pred_train))
    metrics['train_mae'] = mean_absolute_error(y_train, y_pred_train)
    metrics['train_r2'] = r2_score(y_train, y_pred_train)
    metrics['train_pearson_r'], metrics['train_pearson_p'] = pearsonr(y_train, y_pred_train)
    
    # Test metrics
    metrics['test_rmse'] = np.sqrt(mean_squared_error(y_test, y_pred_test))
    metrics['test_mae'] = mean_absolute_error(y_test, y_pred_test)
    metrics['test_r2'] = r2_score(y_test, y_pred_test)
    metrics['test_pearson_r'], metrics['test_pearson_p'] = pearsonr(y_test, y_pred_test)
    
    # Overfitting gap
    metrics['rmse_gap'] = abs(metrics['train_rmse'] - metrics['test_rmse'])
    metrics['r2_gap'] = abs(metrics['train_r2'] - metrics['test_r2'])
    metrics['overfitting_flag'] = metrics['r2_gap'] > 0.1  # 10% tolerance for regression
    
    return metrics


# ============================================================================
# MAIN EVALUATION PIPELINE
# ============================================================================

def main():
    """Main evaluation pipeline."""
    
    print("\n")
    print("="*90)
    print("  [INFO] ADMET XGBOOST 9-MODEL PERFORMANCE ANALYSIS")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*90)
    
    classification_results = []
    regression_results = []
    failed_models = []
    
    for model_name, (folder, target_col, task_type) in ADMET_TASKS.items():
        print(f"\n  Processing: {model_name} ({task_type})")
        
        try:
            # Define paths
            train_path = os.path.join(PROCESSED_DIR, folder, "train.csv")
            valid_path = os.path.join(PROCESSED_DIR, folder, "valid.csv")
            test_path = os.path.join(PROCESSED_DIR, folder, "test.csv")
            model_path = os.path.join(MODEL_OUTPUT_DIR, f"{model_name}.pkl")
            
            # Verify files exist
            for fpath in [train_path, test_path, model_path]:
                if not os.path.exists(fpath):
                    raise FileNotFoundError(f"Missing file: {fpath}")
            
            # Load model
            model = joblib.load(model_path)
            print(f"    [OK] Model loaded: {type(model).__name__}")
            
            # Load and extract features
            df_train = pd.read_csv(train_path)
            df_test = pd.read_csv(test_path)
            
            X_train, y_train = extract_features(df_train, target_col)
            X_test, y_test = extract_features(df_test, target_col)
            print(f"    [OK] Features extracted: Train={X_train.shape}, Test={X_test.shape}")
            
            # Evaluate based on task type
            if task_type == 'classification':
                metrics = evaluate_classification(model, X_train, y_train, X_test, y_test, model_name)
                classification_results.append(metrics)
                print(f"    [OK] Test ROC-AUC: {metrics['test_roc_auc']:.4f}, F1: {metrics['test_f1']:.4f}")
                print(f"      Overfitting gap (AUC): {metrics['auc_gap']:.4f} {'[WARNING] HIGH' if metrics['overfitting_flag'] else '[OK]'}")
            else:
                metrics = evaluate_regression(model, X_train, y_train, X_test, y_test, model_name)
                regression_results.append(metrics)
                print(f"    [OK] Test RMSE: {metrics['test_rmse']:.4f}, R²: {metrics['test_r2']:.4f}")
                print(f"      Pearson R: {metrics['test_pearson_r']:.4f}")
        
        except Exception as e:
            error_msg = str(e)
            print(f"    [ERROR] {error_msg}")
            failed_models.append((model_name, error_msg))
            # FIXED: Continue to next model instead of raising
            continue
    
    # ========================================================================
    # DETAILED REPORTS
    # ========================================================================
    
    print("\n")
    print("="*90)
    print("  [REPORT] CLASSIFICATION MODELS PERFORMANCE REPORT")
    print("="*90)
    
    for metrics in classification_results:
        print(f"\n  {metrics['model_name']}:")
        print(f"    Train → ROC-AUC: {metrics['train_roc_auc']:.4f}, F1: {metrics['train_f1']:.4f}")
        print(f"    Test  → ROC-AUC: {metrics['test_roc_auc']:.4f}, F1: {metrics['test_f1']:.4f}")
        print(f"    Accuracy: {metrics['test_accuracy']:.4f}, Precision: {metrics['test_precision']:.4f}, Recall: {metrics['test_recall']:.4f}")
        print(f"    Confusion Matrix:\n{metrics['confusion_matrix_test']}")
    
    print("\n")
    print("="*90)
    print("  [REPORT] REGRESSION MODELS PERFORMANCE REPORT")
    print("="*90)
    
    for metrics in regression_results:
        print(f"\n  {metrics['model_name']}:")
        print(f"    Train → RMSE: {metrics['train_rmse']:.4f}, MAE: {metrics['train_mae']:.4f}, R²: {metrics['train_r2']:.4f}")
        print(f"    Test  → RMSE: {metrics['test_rmse']:.4f}, MAE: {metrics['test_mae']:.4f}, R²: {metrics['test_r2']:.4f}")
        print(f"    Pearson Correlation (R): {metrics['test_pearson_r']:.4f} (p-value: {metrics['test_pearson_p']:.2e})")
    
    # ========================================================================
    # OVERFITTING ANALYSIS
    # ========================================================================
    
    print("\n")
    print("="*90)
    print("  [ANALYSIS] OVERFITTING GAP ANALYSIS")
    print("="*90)
    
    print("\n  Classification (AUC Gap Tolerance: ≤ 0.05):")
    for metrics in classification_results:
        flag_str = "⚠️  HIGH" if metrics['overfitting_flag'] else "✓ OK"
        print(f"    {metrics['model_name']}: {metrics['auc_gap']:.4f} {flag_str}")
    
    print("\n  Regression (R² Gap Tolerance: ≤ 0.10):")
    for metrics in regression_results:
        flag_str = "⚠️  HIGH" if metrics['overfitting_flag'] else "✓ OK"
        print(f"    {metrics['model_name']}: {metrics['r2_gap']:.4f} {flag_str}")
    
    # ========================================================================
    # SUMMARY STATISTICS
    # ========================================================================
    
    print("\n")
    print("="*90)
    print("  [STATS] SUMMARY STATISTICS")
    print("="*90)
    
    if classification_results:
        avg_test_auc = np.mean([m['test_roc_auc'] for m in classification_results])
        avg_test_f1 = np.mean([m['test_f1'] for m in classification_results])
        
        print(f"\n  Classification ({len(classification_results)} models):")
        print(f"    Avg Test ROC-AUC: {avg_test_auc:.4f}")
        print(f"    Avg Test F1-Score: {avg_test_f1:.4f}")
    
    if regression_results:
        avg_test_r2 = np.mean([m['test_r2'] for m in regression_results])
        avg_test_rmse = np.mean([m['test_rmse'] for m in regression_results])
        
        print(f"\n  Regression ({len(regression_results)} models):")
        print(f"    Avg Test R²: {avg_test_r2:.4f}")
        print(f"    Avg Test RMSE: {avg_test_rmse:.4f}")
    
    # Final status
    success_count = len(classification_results) + len(regression_results)
    total_count = len(ADMET_TASKS)
    
    print("\n")
    print("="*90)
    print(f"  [DONE] Evaluation Complete: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Models evaluated: {success_count}/{total_count}")
    if failed_models:
        print(f"  Failed: {len(failed_models)} model(s)")
        for name, error in failed_models:
            print(f"    - {name}: {error}")
    print("="*90)


if __name__ == "__main__":
    main()
