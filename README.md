[English version](README_EN.md) | [Русская версия](README_RU.md)

## Kaggle Notebook

- [Inference notebook on Kaggle](https://www.kaggle.com/code/wxqryy/stanford-rna-3d-folding-top-1-solution)
- Version: 5
- Private score: 0.26158
- Runtime: ~21 hours on NVIDIA P100
- Based on the public notebook by sigmaborov / amirrezaaleyasin

### My modifications

- Integrated Nucleotide Transformer RNA embeddings
- Added loading of the trained RNA adapter and LoRA weights
- Implemented memory-efficient CPU checkpoint loading
- Added `[CLS]` / `[SEP]` removal and RNA token alignment
- Adapted the Protenix inference pipeline for offline Kaggle execution
- Tested several checkpoints and TBM thresholds

# RNA-LM × Protenix: LLM Embeddings for RNA 3D Structure Prediction

A pipeline that injects RNA language model embeddings into the [Protenix](https://github.com/bytedance/protenix) diffusion model (AlphaFold 3 architecture) via a LoRA adapter, built for the [Stanford RNA 3D Folding — Part 2](https://www.kaggle.com/competitions/stanford-rna-3d-folding-2) Kaggle competition.

**Result:** place 1386 / ~1800, private score 0.261 (TBM baseline: 0.374).  
**Budget:** ~$50 on rented GPU. 
**Time:** ~1 week.

---

## Core Idea

Base Protenix was trained on proteins and handles RNA poorly. The idea: extract embeddings from a dedicated RNA language model (`InstaDeepAI/nucleotide-transformer-500m-1000g`) and feed them into Protenix through a dimension adapter, fine-tuning only LoRA weights instead of the full 370M parameter model.

```
RNA sequence
     │
     ▼
Nucleotide Transformer (500M)  →  1280-dim embeddings
     │
     ▼
LinearNoBias(1280 → 449)       →  adapter layer
     │
     ▼
Protenix diffusion model       →  3D coordinates (X, Y, Z)
     │
     ▼
Predicted RNA structure
```

---

## What's Modified in Protenix

This repo contains **only the files that were changed**. To use them, install Protenix first and replace the originals.

| File                                  | What changed |
|---------------------------------------|-------------|
| `protenix/model/modules/embedders.py` | Added `RNALanguageModelEmbedder` class; injected RNA embedding bridge `LinearNoBias(1280, 449)` with zero-init into `InputFeatureEmbedder` |
| `protenix/model/loss.py`              | Increased `weight_rna` from `5.0` → `15.0` to focus training on RNA and suppress protein/ligand gradients |
| `protenix/data/pipeline/dataset.py`   | Added dynamic `.pt` embedding loading per RNA target; handles `[CLS]`/`[SEP]` token stripping |
| `protenix/model/protenix.py`          | LoRA adapter injection via PEFT; CPU-only checkpoint loading for Kaggle inference (`gc.collect()` memory management) |
| `configs/configs_base.py`             | Added `rna_lm` block to data configs; switched `triangle_multiplicative` to `torch` (cuequivariance bypass); set `weight_rna: 15.0`; crop size 384, dtype bf16 |

---

## Data Pipeline

Scripts in `scripts/` run sequentially and prepare the training dataset from the competition data.

```
scripts/
├── 01_filter_data.py         # Filter by resolution (≤5Å) and sequence length (≤5988 nt)
├── 02_extract_cifs.py        # Extract matching .cif structure files from the archive
├── 03_build_indices.py       # Build Protenix-compatible CSV index from .pkl.gz bioassembly cache
├── 04_generate_embeddings.py # Generate and cache .pt RNA embeddings via Nucleotide Transformer
├── 05_sync_pipeline.py       # Align user sequences with Protenix index, discard orphaned embeddings
└── 06_extract_msa.py         # Extract per-PDB MSA .fasta files and build sequence→path mapping
```

**Output after full run:** `~3390` RNA entries with `.pt` embeddings ready for training.

---

## Setup

### 1. Install Protenix

```bash
git clone https://github.com/bytedance/protenix.git
cd protenix
pip install -r requirements.txt
```

### 2. Apply patches from this repo

Replace the following files in your Protenix directory:

```bash
cp path/to/this/repo/modified/embedders.py       protenix/model/modules/embedders.py
cp path/to/this/repo/modified/loss.py            protenix/model/loss.py
cp path/to/this/repo/modified/dataset.py         protenix/data/pipeline/dataset.py
cp path/to/this/repo/modified/protenix.py        protenix/model/protenix.py
cp path/to/this/repo/modified/configs_base.py    configs/configs_base.py
```

> Exact paths inside Protenix may vary by version. Match by filename.

### 3. Install additional dependencies

```bash
pip install peft transformers
```

### 4. Run data pipeline

Place competition CSV files and archives in the working directory, then run scripts in order:

```bash
python scripts/01_filter_data.py
python scripts/02_extract_cifs.py
python scripts/03_build_indices.py
python scripts/04_generate_embeddings.py
python scripts/05_sync_pipeline.py
python scripts/06_extract_msa.py
```

### 5. Prepare bioassembly cache

```bash
python prepare_training_data.py \
  -i cif_files/ \
  -o protenix_indices_FULL.csv \
  -b bioassembly_data/ \
  -n 4
```

---

## Training

Key flags used (add to your Protenix training command):

```
--train_crop_size 384
--dtype bf16
--lora_rank 8          # r=8 was used; r=64 is recommended (see notes)
--weight_rna 15.0
--triangle_multiplicative torch
--rna_lm_embedding_dir rna_embeddings/
```

Trained on RTX 3090 24GB. Memory usage: **8–12 GB VRAM** (vs 80GB on A100 without these optimizations).

---

## Results & Lessons Learned

| Config | Steps | TBM Threshold | Private Score |
|--------|------:|--------------:|--------------:|
| LoRA `r=8` | 8,500 | 0.1 | 0.261 |
| LoRA `r=8` | 15,000 | 0.3 | 0.172 |
| LoRA `r=64` | 2000 | 0.3 | 0.261 |
| `TBM` baseline | Protenix | 0.1 | 0.374 |

**Key finding — LoRA rank bottleneck:**  
`r=8` appears to be too restrictive for RNA 3D structure prediction. A higher rank (`r=64`) reached the same score (`0.261`) in just `2000` steps, while `r=8` needed `15,000` steps to get there, which strongly suggests a representational bottleneck. For similar tasks, a more realistic range is likely **`r=64–128`** (roughly `30–40M` trainable parameters).

---

## Requirements

Tested with:

```
torch==2.7.1
numpy==2.4.1
transformers
peft
pandas
tqdm
biopython
```

See `requirements.txt` for the full list. Compatibility with older versions is not guaranteed.

---

## Acknowledgements

- [Protenix](https://github.com/bytedance/protenix) by ByteDance — base diffusion model (Apache 2.0)
- [Nucleotide Transformer](https://huggingface.co/InstaDeepAI/nucleotide-transformer-500m-1000g) by InstaDeep — RNA language model
- [Stanford RNA 3D Folding](https://www.kaggle.com/competitions/stanford-rna-3d-folding-2) — competition
