import os
import re
import pandas as pd

from tqdm import tqdm
from Bio.PDB import PDBParser, PPBuilder

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# CONFIG

DATASET_DIR = r"D:\\KAMPUS\\gemastik25\\Data\\dataRaw\\v2020-other-PL"
INDEX_FILE = r"D:\\KAMPUS\\gemastik25\\Data\\dataRaw\\v2020-other-PL\\index\\INDEX_general_PL_data.2020"

MAX_COMPLEXES = 10000

OUTPUT_DATASET = "pdbbind_dataset.csv"


# AFFINITY PARSER

def load_affinity_index(index_file):
    """
    Parse PDBbind index file.

    Returns:
        dict[pdb_id] = affinity_value
    """

    affinity_dict = {}

    with open(index_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:

            if line.startswith("#"):
                continue

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            pdb_id = parts[0].lower()

            # contoh format:
            # 1a1e 2.00 2001 Kd=...
            #
            # Ambil nilai pKd/pKi pada kolom ke-4
            # Jika format index Anda berbeda,
            # sesuaikan bagian ini.

            try:
                affinity = float(parts[3])
                affinity_dict[pdb_id] = affinity
            except:
                continue

    return affinity_dict

# fungsi untuk mengolag data pdb 

def extract_sequence_from_pdb(pdb_file):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure("pdb_structure", pdb_file)

    ppb = PPBuilder()

    sequences = []

    for pp in ppb.build_peptides(structure):
        sequences.append(str(pp.get_sequence()))

    return "".join(sequences)

# LIGAND SMILES

def ligand_to_smiles(folder, pdb_id):

    sdf_file = os.path.join(folder, f"{pdb_id}_ligand.sdf")
    mol2_file = os.path.join(folder, f"{pdb_id}_ligand.mol2")

    mol = None

    if os.path.exists(sdf_file):

        supplier = Chem.SDMolSupplier(sdf_file)

        if len(supplier) > 0:
            mol = supplier[0]

    elif os.path.exists(mol2_file):

        mol = Chem.MolFromMol2File(
            mol2_file,
            sanitize=True
        )

    if mol is None:
        return None

    return Chem.MolToSmiles(mol)

# BUILD DATASET

def build_dataset():

    affinity_dict = load_affinity_index(INDEX_FILE)

    rows = []

    folders = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])

    folders = folders[:MAX_COMPLEXES]

    for pdb_id in tqdm(folders):

        pdb_id = pdb_id.lower()

        folder = os.path.join(DATASET_DIR, pdb_id)

        protein_file = os.path.join(
            folder,
            f"{pdb_id}_protein.pdb"
        )
        pocket_file = os.path.join(folder, f"{pdb_id}_pocket.pdb")

        # Gunakan pocket kalau ada, fallback ke protein
        if os.path.exists(pocket_file):
            seq_file = pocket_file
        else:
            seq_file = None

        if not os.path.exists(protein_file):
            continue

        try:

            sequence = extract_sequence_from_pdb(
                protein_file
            )

            pocket_sequence = extract_sequence_from_pdb(
                seq_file
            )

            smiles = ligand_to_smiles(
                folder,
                pdb_id
            )

            affinity = affinity_dict.get(
                pdb_id,
                None
            )

            if (
                sequence
                and pocket_sequence
                and smiles
                and affinity is not None
            ):

                rows.append({
                    "pdb_id": pdb_id,
                    "sequence": sequence,
                    "pocket_sequence": pocket_sequence,
                    "smiles": smiles,
                    "affinity": affinity
                })

        except Exception as e:

            print(
                f"ERROR {pdb_id}: {e}"
            )

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_DATASET,
        index=False
    )

    print(df.head())
    print(f"\nSaved: {OUTPUT_DATASET}")
    print(f"Samples: {len(df)}")

    return df


# ==========================================================
# SCAFFOLD SPLIT
# ==========================================================

def generate_scaffold(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol
    )


def scaffold_split(
    df,
    train_frac=0.8,
    valid_frac=0.1,
    test_frac=0.1
):

    scaffold_to_indices = {}

    for idx, smiles in enumerate(df["smiles"]):

        scaffold = generate_scaffold(smiles)

        scaffold_to_indices.setdefault(
            scaffold,
            []
        ).append(idx)

    scaffold_sets = sorted(
        scaffold_to_indices.values(),
        key=lambda x: len(x),
        reverse=True
    )

    n_total = len(df)

    train_cutoff = train_frac * n_total
    valid_cutoff = (train_frac + valid_frac) * n_total

    train_idx = []
    valid_idx = []
    test_idx = []

    for scaffold_group in scaffold_sets:

        if len(train_idx) + len(scaffold_group) <= train_cutoff:

            train_idx.extend(scaffold_group)

        elif len(valid_idx) + len(scaffold_group) <= (
            valid_cutoff - train_cutoff
        ):

            valid_idx.extend(scaffold_group)

        else:

            test_idx.extend(scaffold_group)

    train_df = df.iloc[train_idx]
    valid_df = df.iloc[valid_idx]
    test_df = df.iloc[test_idx]

    train_df.to_csv(
        "train.csv",
        index=False
    )

    valid_df.to_csv(
        "valid.csv",
        index=False
    )

    test_df.to_csv(
        "test.csv",
        index=False
    )

    print("\nSplit Summary")
    print("Train:", len(train_df))
    print("Valid:", len(valid_df))
    print("Test :", len(test_df))



if __name__ == "__main__":

    df = build_dataset()

    scaffold_split(df)