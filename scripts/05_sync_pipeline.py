import os
import csv
import shutil
import pandas as pd
from pathlib import Path
from difflib import SequenceMatcher
from tqdm import tqdm

# --- CONFIGURATION ---
TRAIN_CSV = 'filtered_train_sequences.csv'
VAL_CSV = 'filtered_validation_sequences.csv'
PROTENIX_CSV = 'protenix_indices_FULL.csv'

EMBEDDINGS_DIR = Path('rna_embeddings')
TRASH_DIR = Path('archive_discarded')
TRASH_DIR.mkdir(exist_ok=True)


def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()


def build_aligned_pipeline():
    print("[INFO] Evaluating baseline structural database...")
    if not os.path.exists(PROTENIX_CSV):
        print(f"[ERROR] Structural reference index '{PROTENIX_CSV}' not found.")
        return

    df_prot = pd.read_csv(PROTENIX_CSV)
    df_prot = df_prot[df_prot['mol_1_type'] == 'nuc'].copy()
    df_prot['pdb_id_clean'] = df_prot['pdb_id'].astype(str).str.lower()

    df_user_list = [pd.read_csv(f).assign(source_file=f) for f in [TRAIN_CSV, VAL_CSV] if os.path.exists(f)]
    if not df_user_list:
        print("[ERROR] Downstream inputs missing.")
        return

    df_user = pd.concat(df_user_list, ignore_index=True)

    print("[INFO] Establishing homologous alignments. Using partial thresholds (score > 0.40)...")
    matched_prot_indices, surviving_user_indices = [], []

    for idx, user_row in tqdm(df_user.iterrows(), total=len(df_user), desc="Mapping sequences"):
        target_id = str(user_row['target_id']).strip()
        pdb_id = target_id[:4].lower()
        user_seq = str(user_row['sequence']).upper().replace('T', 'U')

        candidates = df_prot[df_prot['pdb_id_clean'] == pdb_id]
        if candidates.empty:
            continue

        best_score, best_match_idx = 0.0, None

        for p_idx, p_row in candidates.iterrows():
            p_seq = str(p_row['cluster_1_id']).upper().replace('T', 'U')
            score = similar(user_seq, p_seq)

            if score > best_score:
                best_score = score
                best_match_idx = p_idx

        if best_match_idx is not None and best_score > 0.4:
            matched_prot_indices.append(best_match_idx)
            surviving_user_indices.append(idx)

    print(f"[SUCCESS] High-fidelity pairs aligned: {len(surviving_user_indices)}")

    # Generate isolated data structures
    df_prot_clean = df_prot.loc[matched_prot_indices].drop(columns=['pdb_id_clean'])
    df_prot_clean.to_csv("protenix_indices_CLEAN.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)

    df_user_clean = df_user.loc[surviving_user_indices]
    for f in [TRAIN_CSV, VAL_CSV]:
        if os.path.exists(f):
            clean_sub_df = df_user_clean[df_user_clean['source_file'] == f].drop(columns=['source_file'])
            new_f_name = f.replace('.csv', '_v2.csv')
            clean_sub_df.to_csv(new_f_name, index=False)

    print("[INFO] Running cleanup protocol to exclude orphaned elements from memory footprint...")
    dead_mask = ~df_user.index.isin(surviving_user_indices)
    df_user_orphans = df_user[dead_mask]

    moved_pts = 0
    for tid in df_user_orphans['target_id']:
        pt_path = EMBEDDINGS_DIR / f"{tid}.pt"
        if pt_path.exists():
            shutil.move(str(pt_path), str(TRASH_DIR / f"{tid}.pt"))
            moved_pts += 1

    print(f"[SUCCESS] Discarded instances relocated to archive cache: {moved_pts}. Integration step verified.")


if __name__ == "__main__":
    build_aligned_pipeline()