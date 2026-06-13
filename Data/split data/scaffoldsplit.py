import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def get_scaffold(smiles):
    try :
        smiles = smiles.strip()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "INVALID"
        return MurckoScaffold.MurckoScaffoldSmiles(mol= mol, includeChirality= False) if mol is not None else ""
    except :
        return "INVALID"

data = pd.read_csv(r"D:\KAMPUS\gemastik25\Data\dataRaw\bace.csv")
print("Mengekstrak data ...")

data["scaffold"] = data["mol"].apply(get_scaffold) #sesuaikan dengan nama untuk kolom yang berisi SMILES

scaffold_sets = {}
for i, scaffold in data["scaffold"].items():
    if scaffold not in scaffold_sets:
        scaffold_sets[scaffold] = []
    scaffold_sets[scaffold].append(i)


scaffold_sets = list(scaffold_sets.values())
scaffold_sets.sort(key= lambda x : len(x), reverse= True)

train_idx, valid_idx, test_idx = [], [], []
target_train_size = int(0.8 * len(data))
target_valid_size = int(0.1 * len(data))

print("Membagi data ...")

for scaffold_grup in scaffold_sets:
    if len(train_idx) + len(scaffold_grup) <= target_train_size:
        train_idx.extend(scaffold_grup)
    elif len(valid_idx) + len(scaffold_grup) <= target_valid_size:
        valid_idx.extend(scaffold_grup)
    else :
        test_idx.extend(scaffold_grup)

train_data = data.iloc[train_idx]
valid_data = data.iloc[valid_idx]
test_data = data.iloc[test_idx]

print("Menyimpan data ...")
train_data.to_csv("train.csv", index= False)
valid_data.to_csv("valid.csv", index= False)
test_data.to_csv("test.csv", index= False)
