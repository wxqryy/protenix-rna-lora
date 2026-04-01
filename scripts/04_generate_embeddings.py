import os
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM

# --- CONFIGURATION ---
CSV_FILES = ['train_sequences.csv', 'validation_sequences.csv']
OUTPUT_DIR = "rna_embeddings/"
MODEL_ID = "InstaDeepAI/nucleotide-transformer-500m-1000g"
MAX_SEQ_LEN = 5988
DTYPE = torch.float16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def generate_features():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[INFO] Initializing language model '{MODEL_ID}' on {DEVICE}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForMaskedLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE
    ).to(DEVICE).eval()

    all_data = [pd.read_csv(f)[['target_id', 'sequence']] for f in CSV_FILES if os.path.exists(f)]
    if not all_data:
        print("[ERROR] Input CSV files missing.")
        return

    full_df = pd.concat(all_data, ignore_index=True).drop_duplicates(subset=['target_id'])
    full_df['seq_len'] = full_df['sequence'].str.len()
    full_df = full_df.sort_values('seq_len')

    print(f"[INFO] Target entries initialized: {len(full_df)}. Initiating 6-mer transformation protocol...")

    with torch.no_grad():
        for _, row in tqdm(full_df.iterrows(), total=len(full_df)):
            target_id = row['target_id']
            seq = row['sequence']

            if len(seq) > MAX_SEQ_LEN:
                continue

            save_path = os.path.join(OUTPUT_DIR, f"{target_id}.pt")
            if os.path.exists(save_path):
                continue

            seq_dna = seq.replace('U', 'T')

            try:
                inputs = tokenizer(
                    seq_dna,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1000
                ).to(DEVICE)

                outputs = model(**inputs, output_hidden_states=True)

                # Process final hidden states [L, H]
                embeddings = outputs.hidden_states[-1].squeeze(0).cpu().to(DTYPE)

                # Trim auxiliary token vectors [CLS] and [SEP]
                embeddings = embeddings[1:-1, :]

                # Dimensionality adaptation and scale match
                upsampled_embeddings = torch.repeat_interleave(embeddings, repeats=6, dim=0)
                final_embeddings = upsampled_embeddings[:len(seq), :]

                torch.save(final_embeddings, save_path)
            except Exception as e:
                print(f"[ERROR] Inference interrupted at ID '{target_id}': {e}")
                torch.cuda.empty_cache()

    print("[SUCCESS] Feature embeddings caching routine completed.")


if __name__ == "__main__":
    generate_features()