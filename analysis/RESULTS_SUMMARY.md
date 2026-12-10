# Paper 5 rerun: results (analysed 6 Dec 2026)

Run: Kaggle notebook `jobinvarghese1/notebook384c11a01d-qlgan-rerun-brisc-2025-paper5`, version 378594211, GPU T4 x2.
It started 5 Dec 2026 17:19 and finished at 19:05 (6,460 s), with no errors.
The PennyLane check passed (maximum difference 4.2 × 10⁻⁷).
Data split: 4,000 training images, 1,000 validation and 1,000 official test images.

## Files

- `../results/`: raw output. It holds `runs.csv` (60 rows), `generators.csv` (40 rows), the `pred_*.npz` predictions, the seed-0 classifier weights, the seed-0 synthetic images and `gradcam.png`.
- `analyse.py` produces `tables/`. Its paired tests reproduce the notebook's `paired_tests.csv` exactly.
- `figures.py` produces `fig_accuracy_vs_fraction`, `fig_paired_differences`, `fig_generator_metrics` and `fig_confusion_100`, each as PNG at 300 dpi and as PDF.
- `fidelity_check.py` and `synth_grid.py` produce `fidelity_check.json` and `synth_grid_f1.00.png`.

## 1. Classification (test set, mean ± SD over 5 seeds)

| Labelled data | Real-only | +Classical | +Quantum |
|---|---|---|---|
| 5 % (200 images) | **0.825 ± 0.025** | 0.811 ± 0.029 | 0.807 ± 0.030 |
| 10 % (400) | **0.858 ± 0.026** | 0.810 ± 0.024 | 0.850 ± 0.021 |
| 25 % (1,000) | **0.921 ± 0.016** | 0.901 ± 0.029 | 0.912 ± 0.010 |
| 100 % (4,000) | 0.966 ± 0.007 | 0.969 ± 0.007 | **0.974 ± 0.005** |

Macro-F1 follows the same pattern. Macro-AUC ranges from 0.95 to 0.999. ECE does not differ consistently between conditions (Holm-corrected p ≥ 0.26).

**Paired tests on accuracy.** There are 12 comparisons in total (3 comparisons × 4 data fractions). Holm correction was applied across all 12. No comparison is significant after correction; the smallest corrected p is 0.10. Four comparisons are significant before correction (p < 0.05):
- +Quantum vs Real-only at 5 %: −1.8 points, 95 % CI [−2.9, −0.7], unadjusted p = 0.010. Quantum lost on all 5 seeds.
- +Classical vs Real-only at 10 %: −4.7 points, CI [−7.5, −2.0], unadjusted p = 0.008. Classical lost on all 5 seeds.
- +Quantum vs +Classical at 10 %: +3.9 points, CI [+0.8, +7.0], unadjusted p = 0.025. Quantum won on all 5 seeds.
- At 100 %, +Quantum vs Real-only: +0.8 points, CI [−0.4, +2.0], p = 0.14.

**Pooled over all 20 seed-and-fraction pairs:**
- +Quantum beat Real-only in 7 of 20 pairs (mean −0.7 points).
- +Classical beat Real-only in 5 of 20 pairs (mean −2.0 points).
- +Quantum beat +Classical in 12 of 20 pairs (mean +1.3 points).

**Conclusion:** augmentation with either generator did not improve classification at any data size. At 5–25 % labels it tended to lower accuracy.

**Design note:** each augmented training set has 1,200 synthetic images, 300 per class. With 5 % labels, that is 5.2 synthetic images for every real one (1,200 vs 232 real images after class balancing). At 25 % the ratio is 1.0 and at 100 % it is 0.26. At 100 %, the augmented models also trained for 920 steps against 730 for real-only, because they had more images and the step count follows the training-set size.

## 2. Generators

Pixel SD measures diversity; higher means more varied. SSIM measures similarity between pairs of samples; higher means less varied.

| | Pixel SD, Q / C | SSIM, Q / C | Class fidelity, Q / C | GAN training time, Q / C |
|---|---|---|---|---|
| 5 % | 0.037 / 0.042 | 0.922 / 0.904 | 0.22 / 0.25 | 2.2 s / 0.7 s |
| 10 % | 0.028 / 0.031 | 0.930 / 0.927 | 0.26 / 0.25 | 3.7 s / 1.4 s |
| 25 % | 0.021 / 0.023 | 0.933 / 0.943 | 0.23 / 0.25 | 8.9 s / 3.4 s |
| 100 % | 0.056 / 0.067 | 0.953 / 0.944 | 0.23 / 0.26 | 34.0 s / 12.8 s |

- **Diversity:** quantum samples had lower pixel SD than classical ones in 16 of the 20 runs. At 100 % this held on all 5 seeds, with a paired p of 0.064. The quantum generator took 2.6–3.1 times longer to train.
- **Class fidelity is at chance (0.25 for four classes) for both generators.** The real-data classifier does not recognise the synthetic images as their intended class.
  - This was verified locally. ResNet-18 was rebuilt, the saved seed-0 weights loaded (all keys matched), and the saved synthetic images classified again. This reproduced the recorded fidelity exactly: 0.250 for quantum and 0.254 for classical.
  - The classifier labelled 1,200 of 1,200 quantum images and 1,179 of 1,200 classical images "meningioma".
  - `synth_grid_f1.00.png` shows why. Both generators decode to a blurry average head outline with no visible lesion. The quantum samples are nearly identical to each other, so they are close to collapsing onto a single image.
  - The cause is the VAE. It was trained for 5 epochs with a 16-dimensional latent space, as in the original notebook, so it can only decode smooth average shapes. **The generators therefore never produced class-specific images.**

## 3. What this means for the paper

1. The original headline still holds and is now better supported: there is no quantum advantage, on the official test set, with 5 seeds, across four data sizes.
2. A new and stronger point: in this pipeline (VAE latent with 16 dimensions and 5 epochs, GANs trained for 5 epochs), neither generator produced class-informative images, and adding them did not help and at low data tended to hurt. Comparing quantum with classical latent generators means little while the decoder is the bottleneck.
3. **Expected reviewer objection:** "the generative pipeline is too weak to test the hypothesis." There are two ways to handle it:
   - (a) State it openly as the main limitation and frame the paper as a controlled replication with a cautionary result.
   - (b) Add one more Kaggle run with a stronger VAE (longer training, larger latent space, verified class fidelity) to test whether the null result holds when the synthetic images do carry class information.
4. **Grad-CAM (`gradcam.png`):** the attention maps are broad and centred, and look alike across the three conditions. They support no claim beyond "the models attend to the brain region".
