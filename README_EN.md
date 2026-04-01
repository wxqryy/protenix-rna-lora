***

# Adapting Protenix for Stanford RNA 3D Folding: embeddings, LoRA, and a $50 budget

I’m 17 years old. While preparing for the Unified State Exam, I decided to check out Kaggle just to see what was interesting there. I noticed a competition from Stanford University on predicting the 3D structure of RNA from its primary sequence — **Stanford RNA 3D Folding — Part 2**.

Then I started exploring the competition dataset and found out that it weighed 310 gigabytes. I had to clean up my disk.

## Filtering
The data was split into evolutionary hints (MSA) in `.fasta` format and 3D structure files in `.cif` format. I downloaded PyMOL to look at the molecules and rotate them around. The data turned out to be quite messy: there were extra protein chains, and some molecules were completely broken apart. There were chains of 3000 nucleotides that in 3D simply ended in empty space.

![Render of one of the RNA structures from the dataset.](screenshots/1.png)

Not without GPT’s help, I wrote several Python scripts that filtered all of this: they removed molecules with poor resolution (I decided not to take anything worse than 5 angstroms). And also chains that were too long: the organizers said in the discussion section that the private dataset would not contain chains longer than 5,500 nucleotides.

In the `Code` section I came across mentions of the Chinese open-source model `Protenix`, which essentially reproduces the architecture of Google’s `AlphaFold 3`. The code and weights were publicly available. However, tests showed that the base version of Protenix handled RNA poorly, meaning it had clearly been trained for proteins. That was when I came up with the idea for a new architecture.

What if I used a foundation model for RNA (the language model `InstaDeepAI/nucleotide-transformer-500m-1000g`), ran RNA sequences through it, obtained embeddings, and then passed them through a dimensionality adapter into the diffusion model `Protenix`? And to avoid training the whole model at once, use `LoRA`.

## Preparing embeddings
The first problem was that the chosen language model works with a context window of 1,024 tokens, while the targets in the competition reach 5,500 nucleotides. I had to split them into overlapping chunks and stitch the embeddings back together with a custom algorithm.

> Only later did I realize that because of this scheme, when the model split long RNA into chunks, it lost some of the dependencies between distant parts of the chain. For the task of spatial folding, this is especially important, because these long-range interactions can significantly affect the geometry.

For three days, my home PC cached 3D tensors around the clock. First, I solved the operating system recursion stack issue by simply launching a thread with an increased stack size. Then I had to write additional synchronization scripts and verify PDB IDs, but one and a half thousand files turned out to be corrupted. In the end, I got a dataset of 3,390 RNAs with `.pt` embeddings.

## Reworking the Protenix architecture and MLOps
When I dug into the Protenix source code, I found hardcoded pipelines for protein ESM embeddings (2,560-dimensional) in the `InputFeatureEmbedder` class. By analogy, I added my own bridge for RNA tokens: a `LinearNoBias(1280, 449)` layer and initialized the weights with `nn.init.zeros_` so that the model wouldn’t explode from random garbage gradients on the very first step.

> I now understand that zero initialization was too crude a solution for the start of training. It would probably have been better to use an initialization scheme aligned with the statistics of the input embeddings so that the adapter would not literally start training from zero.

I also rewrote the loss function — increased `weight_rna` from 5.0 to 15.0. The goal was to teach the network to ignore ligands and proteins, penalizing only RNA errors more heavily. Obviously, I couldn’t afford to retrain the entire 370 million parameter model. My budget was about $50 for GPU rental. I used LoRA adapters with rank 8 (which turned out to be a mistake).

In total, only 3.7 million parameters were sent to the GPU for training. First, I rented a Tesla A100 80GB. As expected, the pipeline would not start because of the mandatory protein `MSA` inputs, which I didn’t have. I had to rewrite the configs right in the console with `sed` and feed the pipeline empty JSON stubs. Then it turned out that the dataloader was looking for `1qd3.pt`, while in my dataset the files were named `1QD3.pt`, but I fixed that quickly too.

## Memory usage optimization
On the A100, I made an interesting discovery: because of `LoRA`, the small crop size `(384)`, batch size `1`, and `bf16` data type, the training pipeline used only `8-12` gigabytes of VRAM. At that point, overpaying for an A100 80GB no longer made any sense. After preparing the final image with weights, modified scripts, and renamed embeddings, I moved to another server with an RTX 3090 24GB.

![The GPU is fully loaded, while memory usage remains within the limits required for training on an RTX 3090.](screenshots/2.png)

There I ran into the classic dependency hell: newer versions of `NumPy` conflicted with `Protenix` dependencies, and the system Python ignored user-installed libraries. In the end, I simply recreated the `venv`, rolled back NumPy, and downloaded the required library versions. But then I ran into a problem related to NVIDIA’s C++ library (`cuequivariance`) for accelerating triangular attention computation. I decided to switch to native `PyTorch` with the `--triangle_multiplicative torch` flag.

> For full-scale training, this part would have to be fixed at the level of accelerated triangle attention computation. Without that, the cost and runtime increase too much.

Iteration time increased from `7-12` seconds to `11-26`, but the process became **`3-4` times more economical**. The model trained for `15,000` steps (4.5 epochs) without OOMs or crashes. Each checkpoint weighed `1.4 GB`.

## Inference
The pipeline was tested in closed `Kaggle` containers for `5–6` hours **without internet access**. To run inference, I uploaded the `LoRA` weights to the platform. Into someone else’s baseline based on `TBM`, I integrated dynamic generation of RNA embeddings, added removal of two extra `[CLS] / [SEP]` tokens, and connected the adapter before loading the LoRA weights.

Kaggle provided **29 GB** of RAM, but the checkpoint occupied almost all of it during loading and crashed the kernel. I had to load the weight dictionary manually into `CPU`, filter the LoRA layers separately, and explicitly call `gc.collect()`. After that, inference stopped crashing and I was able to get the pipeline into a working state.

During training, the internal train metric improved noticeably: `loss` **dropped** from about `~30` to `~7`, and the coordinate error on the training examples also decreased. But this did not translate into the leaderboard score: the final submissions still lagged behind the baseline TBM approach.

The first submission at `8,500` steps with threshold `TBM = 0.1` produced a result of `0.261`.

The second submission at `15,000` steps with `TBM = 0.3` produced `0.172`.

The third run with `LoRA rank=64` `TBM = 0.3`, which only managed to go through `2000` steps, produced `0.261`.

For comparison, the standard `TBM baseline` scored `0.374`. That means that in its current form, my adaptation of Protenix for RNA did not improve the baseline but made it worse. But the experiment still turned out to be useful: it showed that the problem was not only in the data or the budget, but in the adaptation scheme itself — an overly narrow `LoRA rank`, loss of long-range dependencies, and compromises in the computational pipeline.

![Results of my Kaggle submissions: the training metrics improved, but the leaderboard score still remained below the TBM baseline.](screenshots/3.png)

## Conclusion
I built a working `MLOps pipeline`, connected a **language model for nucleotide sequences** and a **diffusion network** using `PEFT`, debugged broken dependencies in open-source software, set up the infrastructure, and optimized `GPU` resource usage.

My main conclusion is this: **the problem was not only in the budget, but also in the chosen adaptation strategy**. `Rank=8` for LoRA turned out to be too narrow a constraint, and the main difficulty was not in training itself, but in reconciling the incompatible assumptions of the two models — RNA embeddings and the protein-oriented Protenix pipeline.

If I were to rerun this experiment, I would first test the idea on short chains and only then scale up the training. Even with an unsuccessful leaderboard result, this experiment still proved useful: it gave me a working pipeline, a set of technical hypotheses, and an understanding of where exactly this architectural combination breaks down.
