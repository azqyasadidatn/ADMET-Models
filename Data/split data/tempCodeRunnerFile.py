import pandas as pd
import rdkit as Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def get_scaffold(smiles):
    try :
        mol = Chem.MolFromSmiles(smiles)
        return MurckoScaffold.GetScaffoldForMol(mol= mol, includeChirality= False) if mol is not None else ""
    except :
        return ""

data = pd.read_csv("D:\KAMPUS\gemastik25\data\BBBP.csv")
print("Mengekstrak data ...")
data["scaffold"] = data["smiles"].apply(