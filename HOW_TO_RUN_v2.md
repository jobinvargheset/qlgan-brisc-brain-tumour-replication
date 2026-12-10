# Paper 5 rerun v2 (stronger VAE): how to run it on Kaggle

The notebook is **`qlgan_rerun_v2.ipynb`**, made from `qlgan_rerun_v2.py` (same code).
The v1 files (`qlgan_rerun.*`, `results/`) are untouched.

## Why v2

In v1 the synthetic images carried no class information (class fidelity 0.25, chance), because the VAE was too weak (16-dim latent, 5 epochs). v2 tests whether the v1 result holds with a stronger generative pipeline. The changes below were fixed on 6 Dec 2026, before any v2 result.

| | v1 | v2 |
|---|---|---|
| VAE latent size | 16 | **64** |
| VAE training | 5 epochs (about 20 to 375 steps) | **3,000 steps** at every fraction; cosine lr 1e-3 to 1e-5; random flips |
| Latents for the GAN | raw encoder means | **standardised** per dimension; de-standardised before decoding |
| GAN training | 5 epochs | **2,000 generator steps** (n_critic 5) at every fraction |
| Generator parameters (Q / C) | 1,648 / 1,632 | 4,768 / 4,752 (both heads grow equally) |
| New diagnostic | none | **reconstruction fidelity**: Real-only classifier accuracy on VAE reconstructions of the 1,000 test images, plus reconstruction MSE |
| Saved examples | 16 images, glioma only (bug) | 16 per class per generator, plus 16 per class real test images and their reconstructions |

Unchanged: circuit (4 qubits, depth 2), 4-dim noise, β, λ, GAN learning rates, 300 synthetic images per class, ResNet-18 and its training, 5 seeds, 4 fractions, splits, metrics, statistics. The Real-only arm is the same code with the same seeds as v1, so it doubles as a reproducibility check.

**How to read the result.** If reconstruction fidelity is high (well above 0.25) but class fidelity stays near 0.25, the GANs are the bottleneck. If both rise, v2 is a fair test of quantum vs classical generators. If reconstruction fidelity stays near 0.25, a VAE of this size cannot carry tumour detail at 128 × 128, and the paper says so.

## Steps (you do these; they use your Kaggle account)

1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and choose `qlgan_rerun_v2.ipynb`. Give it a name such as "QLGAN rerun v2 BRISC 2025 Paper5".
2. **Add Input** → the same "🧠 BRISC 2025" dataset as before.
3. **Settings**: Accelerator **GPU T4 x2** (or P100); Internet **On** (for the PennyLane check only).
4. **Save Version → Save & Run All (Commit)**. Expected time is about 3.5 to 4.5 hours (v1 took 1.8 hours; v2 adds about 5 minutes of VAE and GAN training per unit, 20 units).
5. When it finishes, tell me. I will download the output with the Kaggle CLI into `rerun/results_v2/`, as last time.

## What was checked here (6 Dec 2026, laptop, CPU, smoke mode on tiny fake images)

- The script compiles, runs end to end and writes `runs.csv`, `generators.csv` (with the new `recon_fidelity_test`, `recon_mse_test` and `vae_seconds` columns), `summary.csv`, predictions, weights and the example files.
- Saved examples now hold every class (labels 0, 1, 2, 3), cloned, about 4 MB per file instead of 150 MB.
- Generator parameter counts are 4,768 (quantum) and 4,752 (classical).
- A restart skips finished units.
- Not tested here: the GPU, ResNet-18 with ImageNet weights and the real BRISC data.
