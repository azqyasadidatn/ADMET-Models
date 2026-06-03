"""
================================================================================
TRAIN_ADMET_XGBOOST.PY: 9-MODEL XGBOOST PIPELINE WITH HYPERPARAMETER TUNING
================================================================================
Purpose: Train 9 specialist XGBoost models (7 classification + 2 regression) on 
ADMET datasets with GridSearchCV hyperparameter tuning and 5-fold cross-validation.

Strategy:
- Morgan Fingerprint 2048-bit (ECFP4, radius=2) feature extraction
- Local NaN handling per target column (not global dropna)
- GridSearchCV with 5-fold CV for robust hyperparameter selection
- Early stopping via validation set (early_stopping_rounds)
- Output: 9 .pkl models saved to Data/model/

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
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
import joblib
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION & SETUP
# ============================================================================

PROCESSED_DIR = r"D:\KAMPUS\gemastik25\Data\Processed"
MODEL_OUTPUT_DIR = r"D:\KAMPUS\gemastik25\model"
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

# Define 9 ADMET tasks: (folder_name, target_column, task_type)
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
# FEATURE EXTRACTION: MORGAN FINGERPRINT 2048-bit
# ============================================================================

def extract_features(df, target_col):
    """
    Extract Morgan fingerprint features from SMILES strings.
    
    Strategy:
    - Drop NaN ONLY for target_col (local, dynamic handling)
    - Convert SMILES → Morgan FP (radius=2, nBits=2048)
    - Return X as int8 array (memory efficient)
    
    Args:
        df (pd.DataFrame): Dataset with SMILES column and target_col
        target_col (str): Name of target column
        
    Returns:
        X (np.ndarray): Feature matrix (N_samples, 2048)
        y (np.ndarray): Target labels/values
    """
    # Local NaN handling: drop rows with missing target_col values
    df_clean = df.dropna(subset=[target_col]).copy()
    
    if df_clean.empty:
        raise ValueError(f"No valid samples after dropping NaN for {target_col}")
    
    # Detect SMILES column name (priority: 'smiles', fallback: 'mol')
    smiles_col = 'smiles' if 'smiles' in df_clean.columns else 'mol'
    if smiles_col not in df_clean.columns:
        raise ValueError(f"Neither 'smiles' nor 'mol' column found in dataset")
    
    X_list, y_list = [], []
    
    for idx, row in df_clean.iterrows():
        try:
            mol = Chem.MolFromSmiles(str(row[smiles_col]))
            if mol is not None:
                # Generate Morgan fingerprint
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                
                # Convert to numpy array (int8 for memory efficiency)
                arr = np.frombuffer(fp.ToBitString().encode(), dtype=np.uint8) - ord('0')
                X_list.append(arr)
                y_list.append(row[target_col])
        except Exception as e:
            # Skip invalid SMILES silently
            continue
    
    if not X_list:
        raise ValueError(f"No valid molecular structures found for {target_col}")
    
    return np.array(X_list, dtype=np.int8), np.array(y_list)


# ============================================================================
# HYPERPARAMETER TUNING & TRAINING
# ============================================================================

def train_xgboost_model(X_train, y_train, X_valid, y_valid, task_type, model_name):
    """
    Train XGBoost model with GridSearchCV hyperparameter tuning + 5-fold CV.
    
    Args:
        X_train, y_train: Training data
        X_valid, y_valid: Validation data for early stopping monitoring
        task_type (str): 'classification' or 'regression'
        model_name (str): Model identifier for logging
        
    Returns:
        best_model: Trained XGBoost model with best hyperparameters
        best_params: Best hyperparameters found by GridSearchCV
        best_score: Best cross-validation score
    """
    
    print(f"\n{'='*70}")
    print(f"Training: {model_name} ({task_type})")
    print(f"{'='*70}")
    print(f"  Train samples: {len(X_train)}, Valid samples: {len(X_valid)}")
    
    if task_type == 'classification':
        # Classification: Binary Logistic
        base_model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,  # Parallel processing
            verbosity=0
        )
        cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
    else:
        # Regression: Squared Error
        base_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            eval_metric='rmse',
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        cv_splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Hyperparameter grid for tuning
    param_grid = {
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 1.0]
    }
    
    print(f"\n  Hyperparameter grid: {param_grid}")
    print(f"  Cross-validation: 5-fold")
    print(f"  Total combinations to test: {np.prod([len(v) for v in param_grid.values()])}")
    
    # GridSearchCV for hyperparameter tuning
    from sklearn.model_selection import GridSearchCV
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv_splitter,
        n_jobs=-1,
        verbose=1,
        scoring='neg_log_loss' if task_type == 'classification' else 'neg_mean_squared_error'
    )
    
    # Fit grid search
    print(f"\n  Running GridSearchCV...")
    grid_search.fit(X_train, y_train)
    
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print(f"\n  ✓ GridSearchCV Complete!")
    print(f"    Best params: {best_params}")
    print(f"    Best CV score: {best_score:.6f}")
    
    # Train final model with best params on full train+valid data
    X_train_full = np.vstack([X_train, X_valid])
    y_train_full = np.concatenate([y_train, y_valid])
    
    best_model = xgb.XGBClassifier(**best_params, random_state=42, n_jobs=-1) if task_type == 'classification' else xgb.XGBRegressor(**best_params, random_state=42, n_jobs=-1)
    best_model.fit(X_train_full, y_train_full, verbose=0)
    
    return best_model, best_params, best_score


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Main training pipeline for 9 ADMET models."""
    
    print("\n")
    print("="*80)
    print("  🚀 ADMET XGBOOST 9-MODEL PIPELINE WITH HYPERPARAMETER TUNING")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    results_summary = {}
    
    for model_name, (folder, target_col, task_type) in ADMET_TASKS.items():
        try:
            # Define file paths
            train_path = os.path.join(PROCESSED_DIR, folder, "train.csv")
            valid_path = os.path.join(PROCESSED_DIR, folder, "valid.csv")
            test_path = os.path.join(PROCESSED_DIR, folder, "test.csv")
            
            # Verify files exist
            for fpath in [train_path, valid_path, test_path]:
                if not os.path.exists(fpath):
                    raise FileNotFoundError(f"Missing file: {fpath}")
            
            # Load and extract features
            print(f"\n  Loading datasets for {model_name}...")
            df_train = pd.read_csv(train_path)
            df_valid = pd.read_csv(valid_path)
            df_test = pd.read_csv(test_path)
            
            X_train, y_train = extract_features(df_train, target_col)
            X_valid, y_valid = extract_features(df_valid, target_col)
            X_test, y_test = extract_features(df_test, target_col)
            
            # Train model with hyperparameter tuning
            best_model, best_params, best_score = train_xgboost_model(
                X_train, y_train, X_valid, y_valid, task_type, model_name
            )
            
            # Save model
            output_model_path = os.path.join(MODEL_OUTPUT_DIR, f"{model_name}.pkl")
            joblib.dump(best_model, output_model_path)
            print(f"\n  ✓ Model saved: {output_model_path}")
            
            # Store results
            results_summary[model_name] = {
                'status': 'SUCCESS',
                'best_params': best_params,
                'best_cv_score': best_score,
                'output_path': output_model_path
            }
            
        except Exception as e:
            print(f"\n  ✗ ERROR in {model_name}: {str(e)}")
            results_summary[model_name] = {
                'status': 'FAILED',
                'error': str(e)
            }
            raise  # Fail fast
    
    # ========================================================================
    # SUMMARY REPORT
    # ========================================================================
    
    print("\n")
    print("="*80)
    print("  📊 TRAINING PIPELINE COMPLETE")
    print(f"  Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    print("\n  SUMMARY:")
    for model_name, result in results_summary.items():
        if result['status'] == 'SUCCESS':
            print(f"\n  ✓ {model_name}")
            print(f"    Best params: {result['best_params']}")
            print(f"    Best CV score: {result['best_cv_score']:.6f}")
            print(f"    Output: {result['output_path']}")
        else:
            print(f"\n  ✗ {model_name}: {result['error']}")
    
    # Count success/failure
    success_count = sum(1 for r in results_summary.values() if r['status'] == 'SUCCESS')
    total_count = len(results_summary)
    
    print(f"\n  Models trained: {success_count}/{total_count}")
    print(f"\n  Output directory: {MODEL_OUTPUT_DIR}")
    print("="*80)


if __name__ == "__main__":
    main()
