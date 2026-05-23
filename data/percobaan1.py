import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import joblib

# LOAD DATASET

df = pd.read_csv("bbbp.csv")

# ambil kolom
smiles_list = df["smiles"]
labels = df["p_np"]

# SMILES -> FINGERPRINT

def smiles_to_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=2048
    )

    return np.array(fp)

X = []
y = []

for smiles, label in zip(smiles_list, labels):

    fp = smiles_to_fp(smiles)

    if fp is not None:
        X.append(fp)
        y.append(label)

X = np.array(X)
y = np.array(y)


# TRAIN / VALID / TEST


X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42
)


# MODEL

model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    objective="binary:logistic",
    eval_metric="logloss"
)


# TRAIN


model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    verbose=True
)


# EVALUATION

pred_probs = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, pred_probs)

print(f"Test ROC-AUC: {auc:.4f}")


# SAVE MODEL

joblib.dump(model, "bbbp_xgboost.pkl")

print("Model saved.")