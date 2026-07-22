# Adapting Protenix for Stanford RNA 3D Folding: embeddings, LoRA, and a $50 budget

I’m 17 years old. While preparing for the Unified State Exam, I decided to open Kaggle and see what was happening there. I found a Stanford University competition about predicting the 3D structure of RNA from its primary sequence: **Stanford RNA 3D Folding — Part 2**.

Then I looked at the competition data and found out that the full dataset was around 310 GB. The first practical part of the project was therefore not a model at all. It was cleaning my disk and figuring out which pieces of the dataset I actually needed.

## Filtering the data

The data included evolutionary information in `.fasta` files, molecular structures in `.cif` files, sequence tables, metadata, and several large archives. I installed PyMOL to look at the structures instead of treating them as abstract rows in a CSV.

The dataset was messy. Some structures contained protein chains that were irrelevant to my experiment, some targets had missing residues, and some chains looked broken when rendered. I wrote a set of Python scripts to keep RNA entries, filter by sequence length, use a resolution threshold of 5 Å, extract the necessary structures, and synchronize the remaining PDB IDs with the Protenix data pipeline.

![Render of one of the RNA structures from the dataset.](screenshots/1.png)

The final filtering limit in the published scripts is 5988 nucleotides. After preparing the structures, indices, MSA files, and embeddings, I ended up with about 3390 usable RNA targets.

## Where the idea came from

In the Kaggle Code section I came across Protenix, an open-source biomolecular structure-prediction model with an AlphaFold 3-style architecture. Its code and weights were public, and there were already competition notebooks using it together with template-based modeling.

In my tests, the template-based pipeline was still doing most of the useful work for RNA. I wanted to see whether I could give Protenix an additional representation of the nucleotide sequence.

The idea was simple on paper:

1. run the RNA sequence through a pretrained nucleotide language model;
2. extract the token embeddings;
3. align them with RNA residues in Protenix;
4. project them to the Protenix input dimension;
5. fine-tune the model with LoRA instead of updating all of its parameters.

For the language model I chose `InstaDeepAI/nucleotide-transformer-500m-1000g`.

## Preparing the embeddings

This is the part I originally described incorrectly.

The Nucleotide Transformer accepts up to 1000 tokens, but these are not 1000 individual nucleotides. Its tokenizer uses 6-mers whenever possible, so one token normally represents six bases. That means a sequence of almost 6000 nucleotides can fit into the model context without splitting it into overlapping windows.

The preprocessing script converts `U` to `T`, tokenizes the sequence, takes the final hidden state, removes the special-token vectors, repeats every 6-mer vector six times, and trims the result to the original nucleotide length.

In other words, I did **not** implement a custom overlapping-chunk stitching algorithm. The published code uses a direct 6-mer-to-nucleotide alignment heuristic.

That solved the shape problem, but it also introduced an obvious limitation: all six nucleotide positions inside one 6-mer receive the same vector. On top of that, this Nucleotide Transformer was pretrained on DNA genomes, not specifically on RNA structure. It still provided useful sequence representations, but it was not as natural a match for the task as I first assumed.

My home PC spent several days caching the embeddings. I also had to synchronize target IDs, deal with inconsistent capitalization such as `1qd3.pt` versus `1QD3.pt`, and discard entries whose structures or generated data could not be matched correctly. The resulting tensors were stored as `.pt` files and loaded by target ID during training.

## Changing Protenix

Protenix already had a path for protein ESM embeddings inside `InputFeatureEmbedder`. I used the same general point of integration for nucleotide embeddings.

I added an RNA configuration block and a `LinearNoBias(1280, 449)` projection. The weights were initialized with zeros, and the projected RNA representation was added to `s_inputs`.

Zero initialization was a conservative choice: before training, the new branch contributed nothing and the base model could start from its original behavior. The downside is that the adapter also started with no signal at all. A scale-aware initialization would have been worth testing, but I did not run that comparison during the competition.

The dataset patch loads the cached tensor on CPU, creates a zero-filled feature tensor for the whole target, finds RNA/nucleotide residues, maps residue indices to the cached embeddings, and adds `rna_lm_token_embedding` to the feature dictionary.

For fine-tuning, I injected PEFT LoRA adapters into the Pairformer and diffusion module. The checked-in patch uses:

```text
rank: 8
alpha: 16
dropout: 0.05
targets: linear_q, linear_k, linear_v, linear_o, linear_in, linear_out
```

After that, I froze the rest of the model and kept only the LoRA parameters and `linear_rna_lm` trainable. This reduced the number of trainable parameters to roughly 3.7 million for the main `r=8` run.

I also experimented with a larger RNA coordinate weight. The `MSELoss` patch changes the default `weight_rna` from 5.0 to 15.0. However, the public `configs_base.py` still contains an explicit value of 5.0, which overrides that default. During the experiment I applied 15.0 as a runtime configuration override. Anyone using the published patches needs to set the intended value explicitly.

## Getting the training pipeline to run

My budget for rented GPUs was about $50, so retraining the full model was not an option.

I started on a Tesla A100 80 GB because I had no idea how much memory the modified pipeline would need. The first runs failed before memory became the main problem. Protenix expected data and configuration fields that my RNA-only pipeline did not provide, so I had to prepare empty placeholders for some inputs, fix paths, and repeatedly synchronize the generated files with the dataset indices.

The important surprise was memory usage. With LoRA, crop size 384, batch size 1, and `bf16`, the pipeline used roughly 8–12 GB of VRAM. Paying for an 80 GB A100 no longer made sense, so I moved the experiment to an RTX 3090 with 24 GB.

![The GPU remained fully loaded while memory usage stayed within the range available on an RTX 3090.](screenshots/2.png)

On the new server I ran into dependency conflicts between the Protenix environment, NumPy, CUDA libraries, and the system Python. I eventually recreated the virtual environment and installed a compatible set of packages. I did not preserve that temporary environment as a perfect lockfile, which is why the repository requirements should be treated as a reference snapshot rather than a guaranteed environment for every Protenix version.

The next issue was `cuequivariance`, the NVIDIA C++ acceleration path used for triangular operations. Instead of spending the rest of the budget rebuilding that stack, I switched triangle multiplication to native PyTorch.

Iteration time increased from roughly 7–12 seconds to 11–26 seconds, but moving from the A100 instance to the 3090 reduced the hourly rental cost by approximately three to four times. The main run reached 15,000 steps, about 4.5 epochs, without running out of memory. Each checkpoint was around 1.4 GB.

## Kaggle inference

Kaggle inference had to run without internet access. I started from a public Protenix/TBM notebook by `sigmaborov` / `amirrezaaleyasin` and integrated my experiment into it.

The notebook generated nucleotide embeddings, removed the special-token vectors, attached the RNA projection, and loaded the LoRA weights. Kaggle provided about 29 GB of system RAM, but loading the full checkpoint in the usual way exhausted most of it and crashed the kernel.

For the notebook I changed the loading sequence: load weights on CPU, separate the parameters needed for the adapter/LoRA path, release temporary objects, and only then continue model initialization. Those memory-management changes belong to the Kaggle notebook; they are not implemented inside the published `modified/protenix.py` patch.

After several offline test runs, the notebook completed successfully on an NVIDIA P100. The final run took about 21 hours.

## Results

During training, the internal loss went from about 30 to 7, and the coordinate error on the training examples also decreased. The model was definitely optimizing the training objective. Unfortunately, that improvement did not transfer to the competition score.

| Configuration | Steps | TBM threshold | Private score |
|---|---:|---:|---:|
| LoRA `r=8` | 8500 | 0.1 | 0.261 |
| LoRA `r=8` | 15000 | 0.3 | 0.172 |
| LoRA `r=64` | 2000 | 0.3 | 0.261 |
| TBM baseline | — | 0.1 | 0.374 |

The best score from my modified pipeline was `0.26158`, below the `0.374` TBM baseline. The final competition position was 1386 out of roughly 1800 participants.

![The training metrics improved, but the leaderboard score remained below the TBM baseline.](screenshots/3.png)

The table should not be read as a clean LoRA-rank comparison. The runs used different checkpoints, training lengths, and TBM thresholds. The short `r=64` run showed that a larger rank was still worth investigating, but it did not prove that rank 8 was the single cause of the poor result.

## What probably limited the result

There was no single controlled experiment that isolated the failure, so these are hypotheses rather than proven causes:

- the language model was pretrained on DNA genomes rather than RNA structures;
- repeating one 6-mer embedding over six nucleotide positions discarded nucleotide-level detail;
- the zero-initialized projection may have been too conservative;
- rank 8 may have restricted adaptation capacity;
- only a small number of configurations could be tested within the budget;
- the TBM threshold changed between submissions, making comparisons less clean;
- a decreasing training loss did not guarantee better generalization to unseen RNA structures.

## Conclusion

The final leaderboard result was not good, but the experiment itself worked end to end.

I prepared and filtered the data, generated nucleotide embeddings, patched the Protenix input pipeline, added a trainable projection, injected LoRA into large model components, ran training on rented GPUs, dealt with memory and dependency failures, and finished offline inference on Kaggle.

The main lesson was not simply “use a larger LoRA rank.” It was that connecting two large pretrained models is mostly about the assumptions between them: tokenization, alignment, data distribution, initialization, loss weighting, and evaluation. A tensor fitting into the right shape does not mean that the representation fits the task.

If I repeated the experiment, I would begin with short RNA chains and controlled ablations. I would compare the baseline against the projection alone, several initialization schemes, multiple LoRA ranks, and fixed TBM settings before spending money on a long run.

The experiment did not beat the baseline, but it gave me something more useful than a lucky score: a working pipeline and a much clearer understanding of where the approach needs to change.

## Links and acknowledgements

- [Protenix](https://github.com/bytedance/protenix)
- [Nucleotide Transformer 500M 1000G](https://huggingface.co/InstaDeepAI/nucleotide-transformer-500m-1000g)
- [Stanford RNA 3D Folding — Part 2](https://www.kaggle.com/competitions/stanford-rna-3d-folding-2)
- [Kaggle inference notebook](https://www.kaggle.com/code/wxqryy/stanford-rna-3d-folding-top-1-solution)

Protenix and the patched source files use Apache 2.0. The Nucleotide Transformer model is distributed under `CC-BY-NC-SA-4.0`; the competition data is subject to Kaggle’s competition terms.
