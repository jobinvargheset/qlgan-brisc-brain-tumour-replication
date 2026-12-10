import pandas as pd, numpy as np, glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import t as tdist
from sklearn.metrics import confusion_matrix
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
C = {"Real-only": "#257de0", "+Classical": "#f47230", "+Quantum": "#00b894"}; M = {"Real-only": "o", "+Classical": "s", "+Quantum": "^"}
R = pd.read_csv("results_v2/runs.csv"); G = pd.read_csv("results_v2/generators.csv"); FR = sorted(R.fraction.unique())
xlab = {0.05: "5 %", 0.1: "10 %", 0.25: "25 %", 1.0: "100 %"}
def save(fig, name): fig.savefig(f"analysis_v2/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"analysis_v2/{name}.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 1: accuracy and macro-F1 vs labelled fraction
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, met, lab in zip(axs, ["test_acc", "test_macro_f1"], ["Test accuracy", "Test macro-F1"]):
    for k, (cond, off) in enumerate(zip(C, [-0.12, 0, 0.12])):
        sub = R[R.condition == cond]; mu = sub.groupby("fraction")[met].mean(); sd = sub.groupby("fraction")[met].std()
        x = np.arange(len(FR)) + off
        ax.scatter(np.repeat(x, 5) + np.tile(np.linspace(-0.03, 0.03, 5), len(FR)), sub.sort_values(["fraction", "seed"])[met], s=8, color=C[cond], alpha=0.35, linewidths=0)
        ax.errorbar(x, mu.values, yerr=sd.values, color=C[cond], marker=M[cond], ms=5, lw=2, capsize=0, label=cond)
    ax.set_xticks(range(len(FR))); ax.set_xticklabels([xlab[f] for f in FR]); ax.set_xlabel("Labelled training data used"); ax.set_ylabel(lab)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
axs[0].legend(frameon=False, loc="lower right")
save(fig, "fig_accuracy_vs_fraction")

# Fig 2: paired differences with t-based 95 % CI
A = pd.read_csv("analysis_v2/tables/paired_acc.csv")
comps = ["+Quantum vs Real-only", "+Classical vs Real-only", "+Quantum vs +Classical"]; cc = ["#00b894", "#f47230", "#6a4ce2"]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for j, (comp, col) in enumerate(zip(comps, cc)):
    s = A[A.comparison == comp].sort_values("fraction"); x = np.arange(4) + (j - 1) * 0.22
    ax.errorbar(x, s.mean_diff * 100, yerr=[(s.mean_diff - s.ci_low) * 100, (s.ci_high - s.mean_diff) * 100], fmt="o", color=col, ms=5, lw=2, capsize=0, label=comp)
ax.axhline(0, color="#666666", lw=1); ax.set_xticks(range(4)); ax.set_xticklabels([xlab[f] for f in FR])
ax.set_xlabel("Labelled training data used"); ax.set_ylabel("Accuracy difference (percentage points)"); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="lower right"); save(fig, "fig_paired_differences")

# Fig 3: generator metrics
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, met, lab in zip(axs, ["pixel_std", "global_ssim", "class_fidelity"], ["Pixel SD (diversity)", "Mean pairwise SSIM", "Class fidelity (dashed: chance)"]):
    for cond, off in zip(["+Classical", "+Quantum"], [-0.1, 0.1]):
        s = G[G.generator == cond]; mu = s.groupby("fraction")[met].mean(); sd = s.groupby("fraction")[met].std()
        ax.errorbar(np.arange(4) + off, mu.values, yerr=sd.values, color=C[cond], marker=M[cond], ms=5, lw=2, capsize=0, label=cond)
    if met == "class_fidelity":
        ax.axhline(0.25, color="#666666", lw=1, ls="--")
        rf = G[G.generator == "+Quantum"].groupby("fraction")["recon_fidelity_test"]
        ax.errorbar(np.arange(4), rf.mean().values, yerr=rf.std().values, color="#666666", marker="D", ms=4, lw=1.5, ls=":", capsize=0, label="VAE reconstructions")
        ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.set_xticks(range(4)); ax.set_xticklabels([xlab[f] for f in FR], fontsize=7); ax.set_title(lab, fontsize=9); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=7); fig.supxlabel("Labelled training data used", fontsize=9); fig.tight_layout(); save(fig, "fig_generator_metrics")

# Fig 4: confusion matrices at 100 %, pooled over seeds
LAB = ["Glioma", "Meningioma", "No tumour", "Pituitary"]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, cond in zip(axs, ["Real-only", "Classical", "Quantum"]):
    cm = sum(confusion_matrix(np.load(f)["y"], np.load(f)["p"].argmax(1), labels=range(4)) for f in sorted(glob.glob(f"results_v2/pred_s*_f1.00_{cond}.npz")))
    cmn = cm / cm.sum(1, keepdims=True); ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(LAB, rotation=40, ha="right", fontsize=7); ax.set_yticklabels(LAB if cond == "Real-only" else [], fontsize=7)
    ax.set_title(cond if cond == "Real-only" else "+" + cond, fontsize=9)
fig.supxlabel("Predicted class", fontsize=9); fig.tight_layout(); save(fig, "fig_confusion_100")
print("ok")
