import os
import zipfile
import pandas as pd
from tqdm import tqdm

# --- CONFIGURATION ---
ZIP_FILE = 'PDB_RNA.zip'
CSV_FILES = ['filtered_train_sequences.csv', 'filtered_validation_sequences.csv']
OUTPUT_DIR = 'cif_files/'

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[INFO] Collecting target structural IDs...")
    needed_pdb_ids = set()
    for csv_file in CSV_FILES:
        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            for tid in df['target_id']:
                pdb_id = str(tid)[:4].lower()
                needed_pdb_ids.add(pdb_id)
        else:
            print(f"[WARNING] {csv_file} missing. Skipping.")

    print(f"[INFO] Unique CIF files required: {len(needed_pdb_ids)}")

    print("[INFO] Scanning archive metadata...")
    found_count = 0

    try:
        with zipfile.ZipFile(ZIP_FILE, 'r') as z:
            all_files = z.namelist()
            file_map = {os.path.basename(f).lower(): f for f in all_files if f.lower().endswith(('.cif', '.cif.gz'))}

            for pdb_id in tqdm(needed_pdb_ids, desc="Extracting structures"):
                expected_cif = f"{pdb_id}.cif"
                expected_gz = f"{pdb_id}.cif.gz"

                archive_path, save_name = None, None

                if expected_cif in file_map:
                    archive_path = file_map[expected_cif]
                    save_name = f"{pdb_id.upper()}.cif"
                elif expected_gz in file_map:
                    archive_path = file_map[expected_gz]
                    save_name = f"{pdb_id.upper()}.cif.gz"

                if archive_path:
                    with z.open(archive_path) as source_file:
                        target_path = os.path.join(OUTPUT_DIR, save_name)
                        with open(target_path, 'wb') as out_f:
                            out_f.write(source_file.read())
                    found_count += 1
                else:
                    pass  # Will be flagged during validation step

        print(f"[SUCCESS] Extracted {found_count} out of {len(needed_pdb_ids)} files.")
    except Exception as e:
        print(f"[ERROR] Exception during extraction: {e}")

if __name__ == "__main__":
    main()