# Paper 5 rerun v2 (stronger VAE): results (analysed 6 Dec 2026)

**Run:** Kaggle notebook `jobinvarghese1/qlgan-rerun-v2-brisc-2025-paper5`, GPU T4 x2, torch 2.11.0+cu130 (the same as v1). It ran from 01:32 to 05:26 Maldives time (3 h 54 min) with no errors. The PennyLane check passed (maximum difference 4.2 × 10⁻⁷).

**Design changes from v1** (fixed before any v2 result; see `../HOW_TO_RUN_v2.md`):
- VAE: latent size 64, trained for 3,000 steps.
- GANs: work on standardised latents, trained for 2,000 generator steps.
- New check, reconstruction fidelity: the Real-only classifier's accuracy on VAE reconstructions of the test images.
- Everything else is the same as v1.

**Files:**
- `../results_v2/`: raw output and the run log.
- `analyse.py`: tables and paired tests. Output is in `analyse_output.txt` and `tables/`.
- `figures.py`: the same 4 figures as v1. The class-fidelity panel now also shows the VAE reconstruction ceiling.
- `compare_v1_v2.py`: the v1 vs v2 comparison. Output is in `compare_output.txt`, `v1_vs_v2.json`, `tables/v1_vs_v2_*.csv` and `example_grid_f{0.05,1.00}.png`.

## 1. Did the stronger VAE fix the images? Partly.

| Labelled data | Pixel SD, Q / C (v1 → v2) | Class fidelity, Q / C (v1 → v2) | Recon. fidelity (v2) | Recon. MSE (v2) |
|---|---|---|---|---|
| 5 % | 0.04 / 0.04 → 0.22 / 0.23 | 0.22 / 0.25 → 0.32 / 0.30 | 0.20 ± 0.09 | 0.072 |
| 10 % | 0.03 / 0.03 → 0.20 / 0.21 | 0.26 / 0.25 → 0.29 / 0.27 | 0.16 ± 0.02 | 0.052 |
| 25 % | 0.02 / 0.02 → 0.18 / 0.19 | 0.23 / 0.25 → 0.41 / 0.36 | 0.29 ± 0.04 | 0.037 |
| 100 % | 0.06 / 0.07 → 0.16 / 0.18 | 0.23 / 0.26 → 0.42 / 0.37 | 0.42 ± 0.06 | 0.026 |

- **Diversity:** the collapse is gone. Pixel SD rose 3 to 8 times, and pairwise SSIM fell from about 0.93 to 0.55–0.66.
- **Class fidelity:** it is now above chance (0.25) at 25 % and 100 %, reaching 0.36 to 0.42. It is still far from useful: a real-data classifier recognises fewer than half of the synthetic images as their intended class.
- **Reconstruction is the ceiling, and it is low.** The VAE reconstructions of real test images are recognised only 42 % of the time at 100 % labels. At 5 and 10 % the rate is 0.20 and 0.16, below the 0.25 chance line: the reconstructions are pushed towards a single class (the no-tumour share of the test set is 0.14). `example_grid_f1.00.png` shows why. Reconstructions keep the head outline and coarse shading but lose the lesions. Meningioma reconstructions keep some bright patches; glioma and pituitary tumours vanish.
- **Conclusion:** a 64-dimensional convolutional VAE trained on at most 4,000 MRI slices at 128 × 128 cannot carry tumour detail. The latent generators can only be as class-informative as the decoder allows, and both reach about that ceiling (quantum 0.42 against a ceiling of 0.42 at 100 %).

## 2. Classification: still no benefit from augmentation

Test accuracy, mean ± SD over 5 seeds:

| Labelled data | Real-only | +Classical | +Quantum |
|---|---|---|---|
| 5 % | **0.819 ± 0.024** | 0.811 ± 0.018 | 0.797 ± 0.030 |
| 10 % | **0.855 ± 0.024** | 0.853 ± 0.026 | 0.840 ± 0.023 |
| 25 % | **0.915 ± 0.016** | 0.907 ± 0.014 | 0.905 ± 0.032 |
| 100 % | **0.970 ± 0.007** | 0.968 ± 0.007 | 0.969 ± 0.005 |

- **No comparison is significant,** even before correction. The smallest unadjusted p is 0.14, and every Holm-corrected p is 1.0.
- **Augmentation never raised mean accuracy** at any data size, for either generator. Every mean difference from Real-only is negative, from −0.1 to −2.2 points.
- **Pooled over the 20 seed-and-fraction pairs:**
  - +Quantum beat Real-only in 6 of 20 pairs (mean −1.2 points).
  - +Classical beat Real-only in 4 of 20 (mean −0.5 points).
  - +Quantum beat +Classical in 9 of 20 (mean −0.7 points).
- **The v1 results that were significant before correction did not replicate:**

| Comparison | v1 | v2 |
|---|---|---|
| +Classical vs Real-only at 10 % | −4.7 points | −0.2 points |
| +Quantum vs +Classical at 10 % | +3.9 points | −1.3 points |
| +Quantum vs Real-only at 5 % | −1.8 points | −2.2 points (p = 0.15) |

  The first two moved towards zero. The third is similar in v2 but not significant.

## 3. Quantum vs classical generator

- **Diversity:** the quantum generator is again less diverse. At 25 % and 100 % it has higher SSIM and lower pixel SD on 5 of 5 seeds:

  | Labelled data | SSIM p | Pixel SD p |
  |---|---|---|
  | 25 % | 0.0001 | 0.037 |
  | 100 % | 0.003 | 0.006 |

  This is the same direction as in v1, so it is now seen in two independent runs.
- **Class fidelity:** quantum was slightly higher at every data size (+0.02 to +0.05), but no difference was significant (p = 0.12 to 0.29), and the per-seed SD is about 0.05 to 0.12. This lines up with lower diversity: samples nearer the class mean are easier to classify. Classification accuracy shows no benefit from it.
- **Training time:** 183 s against 68 s per GAN (2.7 times slower), with the circuit simulated exactly on the GPU.

## 4. A new finding: the same code gives different results on a rerun

The Real-only arm is identical code, seeds, GPU type and torch version in v1 and v2. It still gave different results:

| Measure | Value |
|---|---|
| Units with identical accuracy | 1 of 20 |
| Mean absolute difference | 0.9 points |
| SD of the difference | 1.2 points |
| Largest difference | 2.6 points (seed 4, 100 % labels) |
| Test images predicted the same way | 95 % on average (88 % at worst) |

The likely cause is non-deterministic GPU convolution kernels (cuDNN). The notebook did not force deterministic algorithms.

This run-to-run noise is about the same size as every augmentation effect measured in either run. It is strong evidence for the paper's main methodological point: single-run differences of 1 to 3 points between augmentation strategies on this dataset cannot be interpreted.

## 5. What this means for the paper

1. **The null result holds with the stronger pipeline.** In both runs, quantum-latent augmentation gave no gain over real data alone or over a parameter-matched classical generator. That is 2 runs × 5 seeds × 4 data sizes, on the official test set.
2. **The answer to the expected reviewer objection** ("the generator is too weak") is now in the data:
   - Strengthening the VAE removed the mode collapse and lifted class fidelity above chance.
   - Accuracy still did not improve.
   - The reconstruction ceiling (0.42) shows the limit comes from the VAE-latent design at this scale, and it affects quantum and classical generators equally.
3. **Robust differences between the generators:** the quantum generator is consistently less diverse and 2.7 times slower to train.
4. **Reproducibility:** run-to-run GPU non-determinism (SD 1.2 points) is a quantitative caution against the single-run claims common in this literature.

**Suggested framing:** a pre-registered, two-stage replication. Stage 1 is the original pipeline. Stage 2 strengthens the generative model. Both are on the official BRISC test split. Report v1 as the faithful replication and v2 as the robustness check, with the reproducibility finding as a methodological result.
