"""
stratified_split.py

khusus untuk BBBP, karena dataset karena nilai datasenya harus seimbang antara yang positif dan yang negatif
agar nilai ROC AUC tidak terlalu rendah karena ketidakseimbangan kelas
"""
import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split

input_file = r"D:\KAMPUS\gemastik25\Data\dataRaw\BBBP.csv"
output_folder = r"D:\KAMPUS\gemastik25\Data\Processed\BBBP_stratified"

def get_scaffold(smiles):
    try :
        smiles = smiles.strip()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "INVALID"
        return MurckoScaffold.MurckoScaffoldSmiles(mol= mol, includeChirality= False) if mol is not None else ""
    except :
        return "INVALID"

def execute_split(data, train_size=0.7, valid_size=0.2, test_size=0.1):
    scaffold_sets = {}
    for idx, scaffold in data.items():
        if scaffold not in scaffold_sets:
            scaffold_sets[scaffold] = []
        scaffold_sets[scaffold].append(idx)
    scaffold_sets = list(scaffold_sets.values())
    scaffold_sets.sort(key= lambda x : len(x), reverse= True)
    train_idx, valid_idx, test_idx = [], [], []
    target_train_size = int(train_size * len(data))
    target_valid_size = int(valid_size * len(data))

    for scaffold_grup in scaffold_sets:
        if len(train_idx) + len(scaffold_grup) <= target_train_size:
            train_idx.extend(scaffold_grup)
        elif len(valid_idx) + len(scaffold_grup) <= target_valid_size:
            valid_idx.extend(scaffold_grup)
        else :
            test_idx.extend(scaffold_grup)
    return train_idx, valid_idx, test_idx

def main():
    print("Loading dataset...")

    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found.")
        return
    data = pd.read_csv(input_file)
    print("Extracting scaffolds...")
    data["scaffold"] = data["smiles"].apply(get_scaffold)
    print("Performing stratified split...")

    data_negatif = data[data['p_np'] == 0]
    data_positif = data[data['p_np'] == 1]
    train_neg, valid_neg, test_neg = execute_split(data_negatif["scaffold"], 0.7, 0.2, 0.1)
    train_pos, valid_pos, test_pos = execute_split(data_positif["scaffold"], 0.7, 0.2, 0.1)

    train_idx = train_neg + train_pos
    valid_idx = valid_neg + valid_pos
    test_idx = test_neg + test_pos

    train_data = data.iloc[train_idx]
    valid_data = data.iloc[valid_idx]
    test_data = data.iloc[test_idx]
    os.makedirs(output_folder, exist_ok=True)

    train_data.to_csv(os.path.join(output_folder, "train.csv"), index= False)
    valid_data.to_csv(os.path.join(output_folder, "valid.csv"), index= False)
    test_data.to_csv(os.path.join(output_folder, "test.csv"), index= False)
    print("Data split completed and saved to output folder.")

if __name__ == "__main__":
    main()
    