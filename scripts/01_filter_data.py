import os
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
TRAIN_CSV = 'train_sequences.csv'
VAL_CSV = 'validation_sequences.csv'
META_CSV = 'rna_metadata.csv'
EMBEDDINGS_DIR = 'rna_embeddings'

MAX_SEQ_LEN = 5988
MAX_RESOLUTION = 5.0


def filter_dataset():
    print("[INFO] Processing metadata...")
    if not os.path.exists(META_CSV):
        print(f"[ERROR] File {META_CSV} not found.")
        return

    meta_df = pd.read_csv(META_CSV)

    # 1. Filter out entities that are not pure RNA and discard structures with missing residues
    meta_df = meta_df[meta_df['entity_type'] == 'rna']
    meta_df = meta_df[~meta_df['missing_residues'].astype(str).str.lower().isin(['true', '1', 't'])]

    # 2. Keep standard structures (drop unstated resolution unless acceptable, here we drop NaN resolution initially)
    # The logic below combines valid resolution values.
    meta_df['clean_pdb'] = meta_df['pdb_id'].astype(str).str.strip().str.upper()
    res_map = meta_df.drop_duplicates('clean_pdb').set_index('clean_pdb')['resolution'].to_dict()

    kept_targets = set()

    print("[INFO] Filtering sequences based on predefined constraints...")
    for filename in [TRAIN_CSV, VAL_CSV]:
        if not os.path.exists(filename):
            print(f"[WARNING] {filename} not found, skipping.")
            continue

        df = pd.read_csv(filename)
        keep_mask = []

        for _, row in df.iterrows():
            tid = str(row['target_id']).strip()
            pdb_id = tid[:4].upper()
            seq_len = len(str(row['sequence']))

            res = res_map.get(pdb_id, np.nan)

            if seq_len <= MAX_SEQ_LEN and (pd.isna(res) or res <= MAX_RESOLUTION):
                keep_mask.append(True)
                kept_targets.add(tid)
            else:
                keep_mask.append(False)

        filtered_df = df[keep_mask]
        new_filename = f"filtered_{filename}"
        filtered_df.to_csv(new_filename, index=False)
        print(f"  -> [{filename}] processed. Retained: {len(filtered_df)}, Dropped: {len(df) - len(filtered_df)}")

    print(f"[SUCCESS] Clean dataset generated. Valid target count: {len(kept_targets)}")


if __name__ == "__main__":
    filter_dataset()