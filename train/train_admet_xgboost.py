"""
================================================================================
TRAIN_ADMET_XGBOOST.PY: 9-MODEL XGBOOST PIPELINE WITH HYPERPARAMETER TUNING
================================================================================
Purpose: Train 9 specialist XGBoost models (7 classification + 2 regression) on 
ADMET datasets with RandomizedSearchCV hyperparameter tuning and 5-fold cross-validation.

Strategy:
- Morgan Fingerprint 2048-bit (ECFP4, radius=2) feature extraction
- Local NaN handling per target column (not global dropna)
- RandomizedSearchCV with 5-fold CV for fast hyperparameter selection
- Early stopping on validation set during final model training
- Output: 9 .pkl models saved to Data/model/
- Graceful error handling: skip failed models, continue pipeline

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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold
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
                
                # ✅ FIX #2: Direct conversion using ConvertToNumpyArray (was broken before)
                arr = np.zeros((2048,), dtype=np.int8)
                Chem.DataStructs.ConvertToNumpyArray(fp, arr)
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
    Train XGBoost model with RandomizedSearchCV hyperparameter tuning + 5-fold CV.
    ✅ FIXED: Includes early stopping on validation set during final model training.
    
    Args:
        X_train, y_train: Training data
        X_valid, y_valid: Validation data for early stopping monitoring
        task_type (str): 'classification' or 'regression'
        model_name (str): Model identifier for logging
        
    Returns:
        best_model: Trained XGBoost model with best hyperparameters
        best_params: Best hyperparameters found by RandomizedSearchCV
        best_score: Best cross-validation score
    """
    
    print(f"\n{'='*70}")
    print(f"Training: {model_name} ({task_type})")
    print(f"{'='*70}")
    print(f"  Train samples: {len(X_train)}, Valid samples: {len(X_valid)}")
    
    if task_type == 'classification':
        neg = np.sum(y_train== 0)
        pos = np.sum(y_train== 1)
        scale_pos_weight = neg / pos
        # Classification: Binary Logistic
        base_model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='auc',
            scale_pos_weight= scale_pos_weight,
            random_state=42,
            n_jobs=-1,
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
    
    param_grid = {
        'n_estimators': [100, 300, 500],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.6, 0.8],
        'colsample_bytree': [0.6, 0.8],
        'reg_alpha': [0, 0.1, 1.0],
        'min_child_weight': [3, 5,10]

    }
    
    print(f"\n  Hyperparameter grid: {param_grid}")
    print(f"  Tuning strategy: RandomizedSearchCV (n_iter=10, cv=5)")
    
    # ✅ FIX #4: Use RandomizedSearchCV instead of GridSearchCV for speed
    from sklearn.model_selection import RandomizedSearchCV
    
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=10,  # Only 10 random combinations instead of 27
        cv=cv_splitter,
        n_jobs=-1,
        verbose=1,
        random_state=42,
        scoring='roc_auc' if task_type == 'classification' else 'neg_mean_squared_error'
    )
    
    print(f"\n  Running RandomizedSearchCV...")
    random_search.fit(X_train, y_train)
    
    best_params = random_search.best_params_
    best_score = random_search.best_score_
    
    print(f"\n  ✓ RandomizedSearchCV Complete!")
    print(f"    Best params: {best_params}")
    print(f"    Best CV score: {best_score:.6f}")
    
    # ✅ FIX #1: Train final model with early stopping on validation set
    print(f"\n  Training final model with early stopping...")
    
    # Create DMatrix for early stopping
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dvalid = xgb.DMatrix(X_valid, label=y_valid)
    
    # Set up parameters for early stopping
    xgb_params = dict(best_params)
    n_estimators = xgb_params.pop('n_estimators')
    
    if task_type == 'classification':
        xgb_params['objective'] = 'binary:logistic'
        xgb_params['eval_metric'] = 'auc'
        xgb_params['scale_pos_weight'] = scale_pos_weight
    else:
        xgb_params['objective'] = 'reg:squarederror'
        xgb_params['eval_metric'] = 'rmse'
    
    # ✅ FIX #1: Use xgb.train() with early stopping instead of fit()
    best_model = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=n_estimators,
        evals=[(dvalid, 'validation')],
        early_stopping_rounds=20,
        verbose_eval=False
    )
    
    print(f"    ✓ Early stopping triggered at round {best_model.best_iteration}")
    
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
    failed_models = []
    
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
            
        # ✅ FIX #5: Don't raise - instead log error and continue pipeline
        except Exception as e:
            error_msg = str(e)
            print(f"\n  ✗ ERROR in {model_name}: {error_msg}")
            results_summary[model_name] = {
                'status': 'FAILED',
                'error': error_msg
            }
            failed_models.append(model_name)
            # Continue to next model instead of raising
            continue
    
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
            print(f"\n  ✗ {model_name}")
            print(f"    Error: {result['error']}")
    
    # Count success/failure
    success_count = sum(1 for r in results_summary.values() if r['status'] == 'SUCCESS')
    total_count = len(results_summary)
    
    print(f"\n  Models trained: {success_count}/{total_count}")
    print(f"  Failed models: {len(failed_models)}")
    if failed_models:
        print(f"    {', '.join(failed_models)}")
    print(f"\n  Output directory: {MODEL_OUTPUT_DIR}")
    print("="*80)


if __name__ == "__main__":
    main()