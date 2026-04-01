import gzip
import pickle
import pandas as pd
from pathlib import Path
import csv
from tqdm import tqdm

# --- CONFIGURATION ---
BIO_DIR = Path("bioassembly_data")
OUTPUT_NAME = "protenix_indices_FULL.csv"


def fast_extract():
    pkl_files = list(BIO_DIR.glob("*.pkl.gz"))

    if not pkl_files:
        print(f"[ERROR] Source directory '{BIO_DIR}' is empty.")
        return

    records = []
    print("[INFO] Processing pre-compiled binary cache files...")

    for pkl in tqdm(pkl_files, desc="Parsing internal indices"):
        try:
            with gzip.open(pkl, 'rb') as f:
                data = pickle.load(f)

            pdb_id = str(data.get("pdb_id", pkl.stem.split('.')[0]))
            assembly_id = str(data.get("assembly_id", "1"))
            release_date = str(data.get("release_date", "2000-01-01"))
            num_tokens = int(data.get("num_tokens", 0))
            num_prot_chains = int(data.get("num_prot_chains", 0))
            resolution = float(data.get("resolution", -1.0))

            sequences = data.get("sequences", {})

            for ent_id, seq in sequences.items():
                records.append({
                    "entity_1_id": str(ent_id),
                    "chain_1_id": "A",
                    "mol_1_type": "nuc",
                    "cluster_1_id": str(seq),
                    "entity_2_id": "",
                    "chain_2_id": "",
                    "mol_2_type": "",
                    "cluster_2_id": "",
                    "cluster_id": str(seq),
                    "pdb_id": pdb_id,
                    "assembly_id": assembly_id,
                    "release_date": release_date,
                    "num_tokens": num_tokens,
                    "num_prot_chains": num_prot_chains,
                    "resolution": resolution,
                    "type": "chain",
                    "mol_type_group": "intra_nuc",
                    "sub_mol_1_type": "rna",
                    "sub_mol_2_type": "",
                    "eval_type": "intra_rna"
                })
        except Exception:
            continue

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_NAME, index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(f"[SUCCESS] Assembled primary CSV manifest. Extracted {len(df)} rows to {OUTPUT_NAME}.")


if __name__ == "__main__":
    fast_extract()