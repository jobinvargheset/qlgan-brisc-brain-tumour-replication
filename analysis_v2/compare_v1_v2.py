"""v1 vs v2: Real-only reproducibility, effect of the stronger VAE, example grid. Run from rerun/."""
import pandas as pd, numpy as np, torch, glob, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
pd.set_option("display.width", 200)
R1, R2 = pd.read_csv("results/runs.csv"), pd.read_csv("results_v2/runs.csv")
G1, G2 = pd.read_csv("results/generators.csv"), pd.read_csv("results_v2/generators.csv")
out = {}

# 1. Real-only arm: same code, same seeds, same GPU type and torch version -> run-to-run noise
k = ["seed", "fraction"]
a = R1[R1.condition == "Real-only"].set_index(k).sort_index(); b = R2[R2.condition == "Real-only"].set_index(k).sort_index()
d = (b.test_acc - a.test_acc)
print("Real-only v2 - v1 accuracy, per unit (points):"); print((d * 100).round(2).unstack().to_string())
print(f"identical {int((d.abs() < 1e-9).sum())}/20 | mean |diff| {d.abs().mean() * 100:.2f} | max |diff| {d.abs().max() * 100:.2f} | SD {d.std() * 100:.2f} points")
out["realonly_rerun"] = {"identical": int((d.abs() < 1e-9).sum()), "mean_abs_diff_pts": d.abs().mean() * 100,
                         "max_abs_diff_pts": d.abs().max() * 100, "sd_diff_pts": d.std() * 100, "mean_diff_pts": d.mean() * 100}
# same predictions? share of test images predicted the same
agree = []
for f in sorted(glob.glob("results/pred_s*_Real-only.npz")):
    p1 = np.load(f)["p"].argmax(1); p2 = np.load(f.replace("results", "results_v2"))["p"].argmax(1); agree.append((p1 == p2).mean())
print(f"Real-only test predictions identical between runs: mean {np.mean(agree):.3f}, min {np.min(agree):.3f}")
out["realonly_pred_agreement_mean"] = float(np.mean(agree))

# 2. augmentation effect (aug - real-only, same run) in v1 vs v2
rows = []
for ver, R in [("v1", R1), ("v2", R2)]:
    for f in sorted(R.fraction.unique()):
        P = R[R.fraction == f].pivot(index="seed", columns="condition", values="test_acc")
        for c in ["+Quantum", "+Classical"]:
            dd = P[c] - P["Real-only"]; rows.append(dict(version=ver, fraction=f, generator=c, diff_pts=dd.mean() * 100, wins=int((dd > 0).sum())))
E = pd.DataFrame(rows).pivot_table(index=["fraction", "generator"], columns="version", values=["diff_pts", "wins"])
print("\nAugmented minus Real-only accuracy (points) and wins out of 5, v1 vs v2:"); print(E.round(2).to_string())
E.round(3).to_csv("analysis_v2/tables/v1_vs_v2_aug_effect.csv")

# 3. generator diagnostics, v1 vs v2
cols = ["class_fidelity", "pixel_std", "global_ssim"]
GG = pd.concat([G1.assign(version="v1"), G2.assign(version="v2")])
T = GG.groupby(["fraction", "generator", "version"])[cols].mean().unstack("version")
print("\nGenerator diagnostics v1 vs v2:"); print(T.round(3).to_string()); T.round(4).to_csv("analysis_v2/tables/v1_vs_v2_generators.csv")
print("\nVAE reconstruction of test images (v2):"); print(G2[G2.generator == "+Quantum"].groupby("fraction")[["recon_fidelity_test", "recon_mse_test"]].agg(["mean", "std"]).round(3).to_string())

# 4. where do the synthetic images go? class mix under the seed-0, 100 % Real-only classifier is not stored,
#    so report the test-set class shares as the reference for the reconstruction-fidelity floor
yt = np.load("results_v2/pred_s0_f1.00_Real-only.npz")["y"]; shares = np.bincount(yt) / len(yt)
print("\nTest class shares (glioma, meningioma, no_tumor, pituitary):", shares.round(3).tolist())
out["test_class_shares"] = shares.round(4).tolist()
json.dump(out, open("analysis_v2/v1_vs_v2.json", "w"), indent=1)

# 5. example grid from the seed-0 example files: real test image, its reconstruction, quantum, classical
LAB = ["Glioma", "Meningioma", "No tumour", "Pituitary"]
for frac in ["0.05", "1.00"]:
    e = torch.load(f"results_v2/synth_examples_f{frac}.pt", weights_only=False); n = 4
    fig, ax = plt.subplots(4 * 4, n, figsize=(n * 1.25, 4 * 4 * 1.3))
    rows_ = [("Real test", e["test_real"], e["test_labels"]), ("VAE recon.", e["test_recon"], e["test_labels"]),
             ("+Quantum", e["+Quantum"], e["labels"]), ("+Classical", e["+Classical"], e["labels"])]
    for c in range(4):
        for r, (name, X, Y) in enumerate(rows_):
            sel = X[Y == c][:n]
            for j in range(n):
                a_ = ax[c * 4 + r, j]; a_.imshow((sel[j, 0] * 0.5 + 0.5).clamp(0, 1), cmap="gray", vmin=0, vmax=1); a_.set_xticks([]); a_.set_yticks([])
                if j == 0: a_.set_ylabel(f"{LAB[c]}\n{name}", fontsize=6)
    fig.suptitle(f"v2, seed 0, {float(frac) * 100:.0f} % labels", fontsize=8); plt.tight_layout()
    plt.savefig(f"analysis_v2/example_grid_f{frac}.png", dpi=130); plt.close(fig)
print("ok")
