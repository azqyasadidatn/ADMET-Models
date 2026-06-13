"""
PDBbind Feature Engineering
Mengkonversi pdbbind_dataset.csv / train/valid/test.csv menjadi
feature matrix yang siap untuk training model:

  - XGBoost / Random Forest  → Morgan fingerprint + physicochemical
  - MLP                       → fingerprint vector (dense)
  - ESM-2                     → sequence embedding (via ESM API atau lokal)

  run dengan path data lengkap 
  # Contoh kalau CSV ada di D:\KAMPUS\gemastik25\Data\
    python featurize.py --input "D:\KAMPUS\gemastik25\PDBind\train.csv" --output "D:\KAMPUS\gemastik25\PDBind\train_features.csv"
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False
    print("[WARN] RDKit tidak tersedia – fitur ligand tidak akan diekstrak.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# LIGAND FEATURES (Morgan fingerprint + RDKit descriptors)
# ══════════════════════════════════════════════════════════════════════════════

MORGAN_RADIUS = 2
MORGAN_NBITS = 2048
PHYSCHEM_PROPS = [
    "MolWt", "MolLogP", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "TPSA", "NumAromaticRings",
    "NumHeavyAtoms", "RingCount", "FractionCSP3",
]


def compute_morgan_fp(smiles: str) -> Optional[np.ndarray]:
    """Morgan fingerprint sebagai array biner."""
    if not RDKIT_OK:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(
            mol, radius=MORGAN_RADIUS, nBits=MORGAN_NBITS
        )
        return np.array(fp, dtype=np.uint8)
    except Exception:
        return None


def compute_physchem(smiles: str) -> Optional[np.ndarray]:
    """10 physicochemical descriptors dari RDKit."""
    if not RDKIT_OK:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        values = []
        for prop in PHYSCHEM_PROPS:
            fn = getattr(Descriptors, prop, None) or getattr(rdMolDescriptors, prop, None)
            if fn:
                values.append(float(fn(mol)))
            else:
                values.append(np.nan)
        return np.array(values, dtype=np.float32)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# PROTEIN FEATURES (amino acid composition + dipeptide)
# ══════════════════════════════════════════════════════════════════════════════

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def aac_features(sequence: str) -> np.ndarray:
    """
    Amino Acid Composition (AAC) – 20 fitur.
    Proporsi setiap asam amino dalam sequence.
    """
    seq = sequence.upper()
    n = len(seq)
    if n == 0:
        return np.zeros(20, dtype=np.float32)
    return np.array([seq.count(aa) / n for aa in AMINO_ACIDS], dtype=np.float32)


def dpc_features(sequence: str) -> np.ndarray:
    """
    Dipeptide Composition (DPC) – 400 fitur.
    Frekuensi semua pasangan AA berturut-turut.
    """
    seq = sequence.upper()
    n = len(seq) - 1
    pairs = {a + b: 0 for a in AMINO_ACIDS for b in AMINO_ACIDS}
    if n <= 0:
        return np.array(list(pairs.values()), dtype=np.float32)
    for i in range(n):
        dipep = seq[i : i + 2]
        if dipep in pairs:
            pairs[dipep] += 1
    return np.array([v / n for v in pairs.values()], dtype=np.float32)


def ctd_composition(sequence: str) -> np.ndarray:
    """
    CTD Composition (simplified) – 3 kelompok × 7 properti = 21 fitur.
    Physicochemical property grouping dari Dubchak 1995.
    """
    seq = sequence.upper()
    groups = {
        # (hydrophobicity, volume, polarity, polarizability,
        #  charge, secondary structure, solvent accessibility)
        "hydrophobic": set("IVLMFYWCA"),
        "neutral":     set("GSTPY"),
        "hydrophilic": set("HKRDENQ"),
    }
    n = max(len(seq), 1)
    feats = []
    for g in ["hydrophobic", "neutral", "hydrophilic"]:
        cnt = sum(1 for aa in seq if aa in groups[g])
        feats.append(cnt / n)
    return np.array(feats, dtype=np.float32)


def protein_features(sequence: str) -> np.ndarray:
    """Gabungkan AAC + DPC + CTD (total 423 fitur)."""
    return np.concatenate([
        aac_features(sequence),
        dpc_features(sequence),
        ctd_composition(sequence),
    ])


# ══════════════════════════════════════════════════════════════════════════════
# ESM-2 EMBEDDING (opsional)
# ══════════════════════════════════════════════════════════════════════════════

def get_esm2_embeddings(
    sequences: List[str],
    model_name: str = "esm2_t6_8M_UR50D",
    batch_size: int = 4,
    device: str = "cpu",
) -> Optional[np.ndarray]:

    try:
        import torch
        import esm as esm_lib
    except ImportError:
        log.warning(
            "ESM-2 tidak tersedia. Install dengan:\n"
            "  pip install torch fair-esm\n"
            "Menggunakan protein_features() sebagai pengganti."
        )
        return None

    log.info(f"Loading ESM-2 model: {model_name} …")
    model, alphabet = esm_lib.pretrained.load_model_and_alphabet(model_name)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    all_embeddings = []
    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i : i + batch_size]
        data = [(f"seq_{j}", s) for j, s in enumerate(batch_seqs)]
        _, _, tokens = batch_converter(data)
        tokens = tokens.to(device)
        with torch.no_grad():
            results = model(tokens, repr_layers=[model.num_layers])
        reprs = results["representations"][model.num_layers]
        # Mean pooling (ignorasi <cls> dan <eos>)
        for j, (_, seq) in enumerate(data):
            embed = reprs[j, 1 : len(seq) + 1].mean(0).cpu().numpy()
            all_embeddings.append(embed)
        log.info(f"  ESM-2 batch {i // batch_size + 1}/{(len(sequences) + batch_size - 1) // batch_size}")

    return np.vstack(all_embeddings)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN FEATURIZATION
# ══════════════════════════════════════════════════════════════════════════════

def featurize(
    input_csv: str,
    output_csv: str,
    use_esm2: bool = False,
    esm2_model: str = "esm2_t6_8M_UR50D",
    device: str = "cpu",
):
    df = pd.read_csv(input_csv)
    log.info(f"Input: {len(df)} baris dari {input_csv}")

    # ── Ligand features ───────────────────────────────────────────────────────
    log.info("Menghitung Morgan fingerprint …")
    morgan_list, physchem_list = [], []
    for smi in df["smiles"].fillna(""):
        fp = compute_morgan_fp(smi) if smi else None
        pc = compute_physchem(smi) if smi else None
        morgan_list.append(fp if fp is not None else np.zeros(MORGAN_NBITS, dtype=np.uint8))
        physchem_list.append(pc if pc is not None else np.full(len(PHYSCHEM_PROPS), np.nan))

    morgan_arr  = np.vstack(morgan_list)
    physchem_arr = np.vstack(physchem_list)

    # ── Protein features ──────────────────────────────────────────────────────
    if use_esm2:
        log.info(f"Menghitung ESM-2 embedding ({esm2_model}) …")
        seqs = df["sequence"].fillna("").tolist()
        prot_arr = get_esm2_embeddings(seqs, model_name=esm2_model, device=device)
        if prot_arr is None:
            log.info("Fallback ke AAC+DPC+CTD …")
            prot_arr = np.vstack([protein_features(s) for s in seqs])
    else:
        log.info("Menghitung AAC + DPC + CTD …")
        prot_arr = np.vstack([
            protein_features(s) for s in df["sequence"].fillna("")
        ])

    # ── Gabungkan ─────────────────────────────────────────────────────────────
    n_morgan  = morgan_arr.shape[1]
    n_physchem = physchem_arr.shape[1]
    n_prot    = prot_arr.shape[1]

    log.info(
        f"Dimensi fitur: Morgan={n_morgan}, PhysChem={n_physchem}, "
        f"Protein={n_prot}, Total={n_morgan + n_physchem + n_prot}"
    )

    morgan_cols  = [f"fp_{i}" for i in range(n_morgan)]
    physchem_cols = PHYSCHEM_PROPS
    prot_cols    = [f"esm_{i}" if use_esm2 else f"prot_{i}" for i in range(n_prot)]

    df_morgan   = pd.DataFrame(morgan_arr,  columns=morgan_cols)
    df_physchem = pd.DataFrame(physchem_arr, columns=physchem_cols)
    df_prot     = pd.DataFrame(prot_arr,    columns=prot_cols)

    df_out = pd.concat(
        [df[["pdb_id", "affinity"]].reset_index(drop=True),
         df_morgan, df_physchem, df_prot],
        axis=1,
    )

    df_out.to_csv(output_csv, index=False)
    log.info(f"✓ Disimpan: {output_csv}  (shape: {df_out.shape})")
    return df_out


def parse_args():
    p = argparse.ArgumentParser(description="PDBbind Feature Engineering")
    p.add_argument("--input",  required=True, help="Input CSV (misal output/train.csv)")
    p.add_argument("--output", required=True, help="Output feature CSV")
    p.add_argument("--esm2",   action="store_true", help="Gunakan ESM-2 embedding")
    p.add_argument(
        "--esm2_model",
        default="esm2_t6_8M_UR50D",
        help="Nama model ESM-2 (default: esm2_t6_8M_UR50D)",
    )
    p.add_argument("--device", default="cpu", help="PyTorch device (cpu / cuda)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    featurize(
        input_csv=args.input,
        output_csv=args.output,
        use_esm2=args.esm2,
        esm2_model=args.esm2_model,
        device=args.device,
    )
