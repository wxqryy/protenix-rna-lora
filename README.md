[English article](README_EN.md) | [Русская статья](README_RU.md)

# Protenix + RNA Language Model Experiment

An experiment that connects nucleotide language-model embeddings to [Protenix](https://github.com/bytedance/protenix) and fine-tunes the resulting RNA structure-prediction pipeline with LoRA.

The project was built for the [Stanford RNA 3D Folding — Part 2](https://www.kaggle.com/competitions/stanford-rna-3d-folding-2) competition. The final approach did not outperform the template-based baseline, but it produced a working training and offline-inference pipeline under a limited GPU budget.

**Competition result:** 1386 / ~1800, private score `0.26158`  
**TBM baseline:** `0.374`  
**Budget:** about `$50` in rented GPU time  
**Development time:** about one week

## Repository contents

This repository is not a standalone fork of Protenix. It contains the Protenix files that I changed, the data-preparation scripts used during the experiment, and a detailed write-up of the process.

The patches were written against the Protenix version I used during the competition. Internal paths and surrounding code may differ in newer upstream versions, so the files should be reviewed before being copied into another checkout.

```text
.
├── modified/      # patched Protenix files
├── scripts/       # dataset and embedding preparation
├── screenshots/   # experiment screenshots
├── README.md       # technical overview
├── README_EN.md    # full article in English
└── README_RU.md    # full article in Russian
```

## Core idea

The base competition pipeline relied heavily on structural templates. I wanted to test whether a pretrained nucleotide model could provide additional sequence information for RNA targets.

```text
RNA sequence
     │
     ▼
U → T conversion
     │
     ▼
Nucleotide Transformer 500M
6-mer tokens → 1280-dimensional embeddings
     │
     ▼
Per-nucleotide alignment
     │
     ▼
LinearNoBias(1280 → 449)
     │
     ▼
Protenix input representation
     │
     ├── Pairformer + LoRA
     └── Diffusion module + LoRA
     │
     ▼
Predicted RNA coordinates
```

Instead of updating the full Protenix model, the patch injects LoRA adapters into the Pairformer and diffusion module. The LoRA parameters and the RNA projection layer remain trainable; the rest of the model is frozen.

## Patched Protenix files

| File | Change |
|---|---|
| `modified/embedders.py` | Adds an RNA-language-model input to `InputFeatureEmbedder`, projects 1280-dimensional embeddings to the 449-dimensional Protenix input representation, zero-initializes the projection, and adds it to `s_inputs` |
| `modified/dataset.py` | Loads cached `.pt` embeddings by target ID, maps them to RNA/nucleotide residue indices, and adds `rna_lm_token_embedding` to the feature dictionary |
| `modified/protenix.py` | Passes the RNA-LM configuration into the input embedder, injects PEFT LoRA adapters into the Pairformer and diffusion module, and freezes all parameters except LoRA and `linear_rna_lm` |
| `modified/loss.py` | Changes the default `MSELoss.weight_rna` value from `5.0` to `15.0` |
| `modified/configs_base.py` | Adds the `rna_lm` configuration block with embedding dimension and cache directory settings |

### Configuration note

`modified/loss.py` uses `15.0` as the default RNA weight, but `modified/configs_base.py` still passes an explicit `weight_rna: 5.0`. That explicit configuration value takes precedence. During the experiment I used a runtime override for the higher RNA weight; anyone applying these patches must set the desired value explicitly.

The checked-in LoRA configuration uses rank `r=8`, alpha `16`, dropout `0.05`, and targets the attention/projection layers listed in `modified/protenix.py`. The later `r=64` run required changing this configuration manually.

## Embedding preparation

The selected model, [`InstaDeepAI/nucleotide-transformer-500m-1000g`](https://huggingface.co/InstaDeepAI/nucleotide-transformer-500m-1000g), was pretrained on DNA and tokenizes sequences as 6-mers whenever possible. Its maximum sequence length is 1000 tokens, which is enough to represent roughly 6000 nucleotides with 6-mer tokenization.

The preprocessing script:

1. replaces `U` with `T` before tokenization;
2. limits the encoded sequence to 1000 tokens;
3. extracts the final hidden state;
4. removes the special-token vectors;
5. repeats each 6-mer embedding six times;
6. trims the result to the original nucleotide length;
7. saves the result as a half-precision `.pt` tensor.

This alignment is deliberately simple. All six nucleotide positions inside a 6-mer receive the same vector, and the model itself was pretrained on DNA rather than RNA structure data. These are important limitations of the experiment.

## Data pipeline

The scripts in `scripts/` were run sequentially:

```text
scripts/
├── 01_filter_data.py
├── 02_extract_cifs.py
├── 03_build_indices.py
├── 04_generate_embeddings.py
├── 05_sync_pipeline.py
└── 06_extract_msa.py
```

| Script | Purpose |
|---|---|
| `01_filter_data.py` | Keeps RNA entries up to 5988 nucleotides and structures with acceptable or unspecified resolution, using 5 Å as the threshold |
| `02_extract_cifs.py` | Extracts the required `.cif`/`.cif.gz` structures from the archive |
| `03_build_indices.py` | Builds a Protenix-compatible CSV manifest from prepared bioassembly caches |
| `04_generate_embeddings.py` | Generates and caches Nucleotide Transformer embeddings |
| `05_sync_pipeline.py` | Synchronizes target IDs, Protenix indices, structures, and cached embeddings |
| `06_extract_msa.py` | Extracts per-target MSA files and builds the sequence-to-path mapping |

The final working dataset contained about `3390` RNA targets with cached embeddings.

## Applying the patches

### 1. Install Protenix

Follow the upstream installation instructions first:

```bash
git clone https://github.com/bytedance/protenix.git
cd protenix
pip install -r requirements.txt
```

### 2. Replace the corresponding files

From the Protenix repository root:

```bash
cp /path/to/protenix-rna-lora/modified/embedders.py \
  protenix/model/modules/embedders.py

cp /path/to/protenix-rna-lora/modified/loss.py \
  protenix/model/loss.py

cp /path/to/protenix-rna-lora/modified/dataset.py \
  protenix/data/pipeline/dataset.py

cp /path/to/protenix-rna-lora/modified/protenix.py \
  protenix/model/protenix.py

cp /path/to/protenix-rna-lora/modified/configs_base.py \
  configs/configs_base.py
```

Exact paths can vary between Protenix versions. Match the files by their role rather than copying blindly into a newer checkout.

### 3. Install the additional libraries

```bash
pip install transformers peft
```

`requirements.txt` records the main packages from the experiment environment, but it is not a complete lockfile for every Protenix/CUDA combination. Protenix upstream dependencies must be installed as well.

### 4. Prepare the data

Place the competition CSV files, metadata, structure archive, bioassembly cache, and MSA archive in the working directory expected by the scripts. Then run:

```bash
python scripts/01_filter_data.py
python scripts/02_extract_cifs.py
python scripts/03_build_indices.py
python scripts/04_generate_embeddings.py
python scripts/05_sync_pipeline.py
python scripts/06_extract_msa.py
```

### 5. Enable RNA embeddings

The checked-in configuration keeps the feature disabled by default. Before training, set:

```yaml
rna_lm:
  enable: true
  embedding_dim: 1280
  embedding_dir: /absolute/path/to/rna_embeddings
```

The experiment used the following effective settings through runtime configuration overrides:

```text
train_crop_size: 384
dtype: bf16
triangle_multiplicative: torch
RNA loss weight: 15.0
LoRA rank: 8 for the main run
batch size: 1
```

The exact command-line syntax depends on the upstream Protenix configuration entrypoint used in a given version.

## Kaggle inference notebook

- [Protenix + RNA Language Model Experiment](https://www.kaggle.com/code/wxqryy/stanford-rna-3d-folding-top-1-solution)
- Notebook version: `5`
- Private score: `0.26158`
- Runtime: about `21 hours` on an NVIDIA P100
- Built on a public TBM/Protenix notebook by `sigmaborov` / `amirrezaaleyasin`

For the Kaggle run I integrated on-the-fly nucleotide embedding generation, removed the extra special-token vectors, loaded the model and adapter weights under the platform memory limit, and adapted the pipeline for offline execution. Those notebook-specific loading changes are part of the Kaggle notebook rather than `modified/protenix.py`.

## Experiments and results

| Configuration | Steps | TBM threshold | Private score |
|---|---:|---:|---:|
| LoRA `r=8` | 8500 | 0.1 | 0.261 |
| LoRA `r=8` | 15000 | 0.3 | 0.172 |
| LoRA `r=64` | 2000 | 0.3 | 0.261 |
| TBM baseline | — | 0.1 | 0.374 |

The configurations were not controlled ablations: rank, training duration, checkpoint, and TBM threshold changed between submissions. The table therefore records what was tested, but it does not prove that LoRA rank alone caused the score difference.

During training, the internal loss decreased from roughly `30` to `7`, but the leaderboard score remained below the template-based baseline. The model was learning the training objective; the added representation simply did not generalize into a better competition submission.

## What I would change next

- use a model pretrained specifically for RNA rather than DNA genomes;
- replace repeated 6-mer vectors with a better nucleotide-level alignment strategy;
- compare zero initialization with a scale-aware initialization for the RNA projection;
- run controlled ablations for the adapter, LoRA rank, loss weight, and TBM threshold;
- validate on short chains first before scaling the experiment;
- preserve the exact environment and configuration for every run.

## Acknowledgements and licenses

- [Protenix](https://github.com/bytedance/protenix) by ByteDance — Apache 2.0
- [Nucleotide Transformer](https://huggingface.co/InstaDeepAI/nucleotide-transformer-500m-1000g) by InstaDeep, NVIDIA, and TUM — model license `CC-BY-NC-SA-4.0`
- [Stanford RNA 3D Folding — Part 2](https://www.kaggle.com/competitions/stanford-rna-3d-folding-2) — competition data and evaluation
- the authors of the public Kaggle notebook used as the inference/TBM starting point

The source files in this repository are distributed under the included Apache 2.0 license. Model weights and competition data remain subject to their own licenses and terms.
