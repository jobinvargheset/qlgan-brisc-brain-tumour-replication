# Paper 5 rerun: how to run it on Kaggle

The notebook is **`qlgan_rerun.ipynb`**. It was made from `qlgan_rerun.py`, which holds the same code.

**What it does:**
- the same pipeline as the trainer's notebook (β-VAE → 4-qubit or classical latent cWGAN-GP → ResNet-18), with the same hyperparameters;
- 5 seeds, with the VAE and both GANs retrained for each seed;
- 4 labelled-data fractions: 5 %, 10 %, 25 % and 100 %;
- results reported on the **official BRISC 2025 test split**.

The plan was fixed on 5 Dec 2026, before any results.

## Steps (you do these; they use your Kaggle account)

1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and choose `qlgan_rerun.ipynb`.
2. **Add Input** → search "BRISC 2025" → add the dataset used by the original notebook (the one titled "🧠 BRISC 2025").
3. In the right panel, under **Settings**, choose these options:
   - Accelerator: **GPU T4 x2** (or P100).
   - Internet: **On**. This is only needed so the first check cell can install PennyLane and compare it with the built-in simulator.
4. Click **Save Version → Save & Run All (Commit)**. The run continues in the background, so the browser can be closed. Expected time is about 3–5 hours, within Kaggle's 12-hour limit and 30 GPU-hours per week.
5. When it finishes, open the version → **Output** → download the **`results`** folder (or "Download all"). Put it here, as `rerun/results/`.
6. Tell me it is there. I will run the analysis and rewrite the paper from those numbers.

**If the run stops partway** (time limit or error): run the notebook again. Finished (seed, fraction) units are kept in `results/runs.csv` and skipped. With a commit, the output of the previous version must first be added as input; it is simpler to make sure step 4 finishes.

## What was checked here (5 Dec 2026, on this laptop, CPU only)

- **Quantum simulator:** the batched state-vector simulator matches an independent 16×16 Kronecker-product calculation to 3 × 10⁻⁷, and its gradients are finite. On Kaggle, the first check cell also compares it with PennyLane and stops the run if they differ by more than 10⁻⁴.
- **Whole pipeline:** it ran end to end on tiny random images (smoke mode: tiny CNN, 1 epoch). It writes `runs.csv`, `generators.csv`, `summary.csv`, the predictions, the model weights and the synthetic examples. A restart correctly skips finished units.
- **Not tested here:** ResNet-18 with ImageNet weights, the GPU and the real BRISC data. These only exist on Kaggle.

## Changes from the original notebook (to report in the Methods)

| | Original | Rerun |
|---|---|---|
| Evaluation | Best validation accuracy, reported on the same validation set | Best epoch chosen on validation; reported on the **official test set** (1,000 images) |
| Seeds | 3; VAE and GAN trained once | 5; VAE and GANs **retrained** for each seed |
| Labelled data | 100 % only | 5 / 10 / 25 / 100 % (stratified); VAE and GANs trained on the subset only |
| Classifier training | 5 epochs | 5 epochs, with at least 500 steps for the small subsets; best of 5 validation checks |
| Circuit simulation | PennyLane `default.qubit`, parameter shift, one sample at a time, on the CPU | Exact batched state vector in PyTorch on the GPU, autograd (checked against PennyLane). The label embedding now also gets gradients through the circuit. |
| Metrics | Accuracy, per-class report, AUC plot | Accuracy, macro-F1, macro-AUC, ECE, per-class F1; generator pixel SD, global SSIM, latent nearest-neighbour distance, class fidelity |
| Statistics | Paired t-test, Wilcoxon, CI with 1.96 | Paired t-test, Wilcoxon (n = 5), CI with t(n−1), Holm over all comparisons |
