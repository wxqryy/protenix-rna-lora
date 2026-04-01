import os
import zipfile
import pandas as pd
import json
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURATION ---
CSV_FILE = "protenix_indices_CLEAN.csv"
ZIP_FILE = "MSA.zip"
OUTPUT_DIR = Path("msa_files")
JSON_OUT = "msa_mapping.json"

def compile_msa_profiles():
    if not os.path.exists(CSV_FILE) or not os.path.exists(ZIP_FILE):
        print("[ERROR] Required references (CSV/Archive) not located in root.")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(CSV_FILE)

    print("[INFO] Decoding archive topological data structure...")
    try:
        with zipfile.ZipFile(ZIP_FILE, 'r') as z:
            all_files = z.namelist()
            file_map = {Path(f).name.lower(): f for f in all_files if f.lower().endswith('.fasta')}

            unique_pdbs = df['pdb_id'].astype(str).str.upper().unique()
            print(f"[INFO] Queued alignments tracking request: {len(unique_pdbs)}")

            mapping = {}
            extracted, missing = 0, 0

            for pdb_id in tqdm(unique_pdbs, desc="Extracting alignments"):
                expected_name = f"{pdb_id}.MSA.fasta".lower()
                if expected_name in file_map:
                    out_path = OUTPUT_DIR / f"{pdb_id}.MSA.fasta"
                    if not out_path.exists():
                        with z.open(file_map[expected_name]) as source, open(out_path, "wb") as target:
                            target.write(source.read())
                        extracted += 1
                else:
                    missing += 1

            for _, row in df.iterrows():
                seq, pdb_id = str(row['cluster_1_id']), str(row['pdb_id']).upper()
                if (OUTPUT_DIR / f"{pdb_id}.MSA.fasta").exists():
                    mapping[seq] = f"./msa_files/{pdb_id}.MSA.fasta"

        with open(JSON_OUT, "w") as f:
            json.dump(mapping, f, indent=4)

        print(f"[SUCCESS] Sequences isolated: {extracted}. Map exported as '{JSON_OUT}'. Processing logic sequence passed.")
    except Exception as e:
        print(f"[ERROR] Zip operation failed with exception context: {e}")

if __name__ == "__main__":
    compile_msa_profiles()