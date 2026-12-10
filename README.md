# Quantum-latent GAN augmentation for brain tumour MRI classification: a parameter-matched two-stage replication (BRISC 2025)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25031246.svg)](https://doi.org/10.5281/zenodo.25031246)

Code and results for the article

> Varghese, J. (2026). *Does a variational quantum latent generator help brain tumour MRI classification? A parameter-matched two-stage replication with circuit-level diagnostics.* Manuscript submitted.

The study tests whether a 4-qubit, depth-2 variational circuit used as the latent generator of a conditional Wasserstein GAN improves four-class brain tumour MRI classification (glioma, meningioma, no tumour, pituitary). It is compared with:

- real data alone;
- a classical generator with the same head and almost the same parameter count.

A β-VAE encodes 128 × 128 slices. The generators produce class-conditional latents, which are decoded and added to the training set of a ResNet-18. Every arm runs with 5 seeds and 4 labelled-data fractions (5, 10, 25 and 100 %), scored on the official 1,000-image BRISC 2025 test split.

There are two runs:

- **Run 1** is a faithful replication of the original pipeline.
- **Run 2** uses a stronger VAE. Its changes were fixed before any of its results were seen (see `HOW_TO_RUN_v2.md`).

## Contents

| Path | What it is |
|---|---|
| `qlgan_rerun.ipynb` / `.py` | Run 1 notebook (Kaggle, NVIDIA T4). The `.py` file holds the same code. |
| `qlgan_rerun_v2.ipynb` / `.py` | Run 2 notebook: VAE latent 64, 3,000 VAE steps, standardised latents, 2,000 GAN steps, reconstruction-fidelity check. |
| `HOW_TO_RUN.md`, `HOW_TO_RUN_v2.md` | How each run was set up on Kaggle, and what run 2 changed and why. |
| `notebook384c11a01d-qlgan-rerun-brisc-2025-paper5.log` | Kaggle log of run 1 (the run 2 log is in `results_v2/`). |
| `results/`, `results_v2/` | Raw outputs: per-run metrics (`runs.csv`, `summary.csv`), generator diagnostics (`generators.csv`), paired tests, run metadata, and test-set predictions of all 60 classifiers in each run (`pred_s{seed}_f{fraction}_{arm}.npz`). |
| `analysis/`, `analysis_v2/` | Paired statistics with Holm correction (`analyse.py`), figures (`figures.py`), output tables, the class-fidelity re-check (`analysis/fidelity_check.py`), and the run 1 vs run 2 comparison (`analysis_v2/compare_v1_v2.py`). |
| `manuscript/make_assets.py` | Builds the article's figures and `assets/manuscript_data.json`, which holds every number quoted in the article. |
| `manuscript/make_quantum_assets.py` | Circuit-level analysis: circuit diagram, Bloch-sphere geometry, expressibility and Meyer–Wallach entanglement against depth, effective dimension of the readouts, and the 3D accuracy and feature-space figures. Writes `assets/quantum_data.json`. |
| `manuscript/assets/` | All figures (PNG and PDF) and the two JSON number files. |

## Not included

These large tensor files are not in the repository, because each is 45–160 MB:

- the trained seed-0, 100 % classifier weights (`*_s0_f1.pt`);
- the saved synthetic-image tensors (`synth_examples_f*.pt`, `synth_full_f1.00_*.pt`).

Running the notebooks makes them again. These scripts need them:

- `analysis/synth_grid.py`;
- `analysis/fidelity_check.py`;
- `analysis_v2/compare_v1_v2.py` (example grids);
- the example-image figure in `make_assets.py`;
- the feature-space figure in `make_quantum_assets.py`.

Every table, statistic and other figure can be rebuilt from the files included here.

## Reproducing

1. **Data.** BRISC 2025 (four-class brain tumour MRI) is public on Kaggle. Add it as notebook input as described in `HOW_TO_RUN.md`.
2. **Runs.** Import each notebook into Kaggle, choose a GPU, and use *Save & Run All*. Run 1 took 1 h 48 min and run 2 took 3 h 54 min on a T4. Seeds are fixed, but GPU kernels are not deterministic. Re-running identical code changed accuracy by up to 2.6 points.
3. **Analysis.** Run every script from the repository root, for example:
   ```
   pip install -r requirements.txt
   python analysis/analyse.py
   python analysis/figures.py
   python analysis_v2/analyse.py
   python analysis_v2/figures.py
   python manuscript/make_assets.py
   python manuscript/make_quantum_assets.py
   ```

## Licence and citation

MIT (see `LICENSE`). Please cite the article above; `CITATION.cff` gives the details. BRISC 2025 is under its own licence.

## Acknowledgement

Nirmal Gaud (Founder & CEO, Cognitia Research, Think(AI), Madhya Pradesh, India) helped with the Python coding of the Kaggle notebooks, including the exploratory notebook from which the pipeline was developed.
