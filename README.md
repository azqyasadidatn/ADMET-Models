# Protein-Ligand Binding Affinity Prediction using ESM-2 and Machine Learning

A computational drug discovery pipeline for predicting protein-ligand binding affinity using structural bioinformatics, protein language models (ESM-2), and machine learning.

---

## Project Overview

This project aims to predict the binding affinity between proteins and ligands using data from the PDBbind v2020 database.

The pipeline consists of:

1. ADMET Screening
2. Protein-Ligand Data Processing
3. Feature Extraction
4. Machine Learning Modeling
5. Binding Affinity Prediction

---

## Workflow

### Part 1 — ADMET Prediction

```text
MoleculeNet Dataset
        │
        ▼
 Scaffold Split
        │
        ▼
 Morgan Fingerprint
        │
        ▼
    XGBoost
        │
        ▼
 ADMET Models (.pkl)
```

### Supported ADMET Tasks

| Dataset | Description |
|----------|------------|
| BBBP | Blood-Brain Barrier Penetration |
| Clintox | Clinical Toxicity |
| Delaney | Aqueous Solubility |
| Lipophilicity | Molecular Lipophilicity |
| Tox21 | Toxicity Screening |

---

## Part 2 — Binding Affinity Prediction

### Raw Dataset

Source:

- PDBbind v2020

Each complex contains:

```text
4ayw/
├── 4ayw_protein.pdb
├── 4ayw_pocket.pdb
├── 4ayw_ligand.sdf
├── 4ayw_ligand.mol2
```

---

## Data Processing Pipeline

```text
PDBbind Folder
        │
        ▼
Folder Scanning
        │
        ▼
Feature Extraction
        │
        ▼
pdbbind_dataset.csv
```

### Extracted Information

For each protein-ligand complex:

| Feature | Source |
|----------|----------|
| pdb_id | Folder name |
| sequence | *_protein.pdb |
| pocket_sequence | *_pocket.pdb |
| smiles | *_ligand.sdf / *.mol2 |
| affinity | INDEX_general_PL_data.2020 |

---

## Generated Dataset

Example:

| pdb_id | sequence | pocket_sequence | smiles | affinity |
|---------|---------|---------|---------|---------|
| 4ayw | MKTLV... | GATKP... | CCOCCN... | 7.8 |
| 1g9s | AKLFM... | VLTGS... | CCNCCC... | 8.1 |

---

## Dataset Splitting

To avoid scaffold leakage:

```text
pdbbind_dataset.csv
        │
        ▼
 Scaffold Split
        │
 ┌──────┼──────┐
 ▼      ▼      ▼
Train  Valid  Test
```

Output:

- train.csv
- valid.csv
- test.csv

---

## Baseline Models

Ligand-only models.

Input:

```text
SMILES
   │
   ▼
Morgan Fingerprint
   │
   ▼
Machine Learning
```

Models:

- XGBoost
- Random Forest
- Multi-Layer Perceptron (MLP)

---

## Protein Representation Learning

Protein sequences are embedded using Facebook AI's Evolutionary Scale Modeling.

```text
Protein Sequence
        │
        ▼
       ESM-2
        │
        ▼
Protein Embedding
```

---

## Fusion Architecture

Final model combines ligand and protein information.

```text
Morgan Fingerprint
        +
ESM-2 Embedding
        │
        ▼
 Feature Fusion
        │
        ▼
 Affinity Model
```

---

## Final Binding Affinity Model

Input:

- Ligand SMILES
- Protein Sequence

Features:

- Morgan Fingerprint
- ESM-2 Embedding

Algorithms:

- XGBoost
- Random Forest
- MLP

Output:

- Predicted Binding Affinity

---

## Experimental Results

| Model | RMSE | MAE | R² |
|---------|---------|---------|---------|
| XGBoost | 1.50 | 1.21 | 0.18 |
| Random Forest | 1.49 | 1.21 | 0.20 |
| MLP | 1.48 | 1.16 | 0.21 |

Current best model:

**MLP + ESM-2 Fusion**

---

## Repository Structure

```text
GEMASTIK25/
│
├── Data/
│   ├── Processed/
│   └── split data/
│
├── train/
│   ├── train_binding_xgboost.py
│   ├── train_binding_rf.py
│   ├── train_binding_mlp.py
│
├── utils/
│
├── featurize.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Reproducing Experiments

### 1. Download Dataset

Download PDBbind v2020 from the official source.

Place it in:

```text
Data/dataRaw/v2020-other-PL/
```

---

### 2. Build Dataset

```bash
python PDBindSplit.py
```

---

### 3. Extract Features

```bash
python featurize.py
```

---

### 4. Train Models

```bash
python train_binding_xgboost.py

python train_binding_rf.py

python train_binding_mlp.py
```

---

## Technologies

- Python
- RDKit
- BioPython
- Pandas
- Scikit-Learn
- XGBoost
- PyTorch
- ESM-2
- PDBbind
- MoleculeNet

---

## Future Work

- Graph Neural Networks (GNN)
- ChemBERTa / MolFormer
- Pocket-aware Protein Representation
- Cross-Attention Fusion
- Deep Learning Affinity Models
- Molecular Docking Integration

---

## Authors

Developed for computational drug discovery and binding affinity prediction research.
