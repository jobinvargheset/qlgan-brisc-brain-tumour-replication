import torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, sys
LABELS = ["Glioma", "Meningioma", "No tumour", "Pituitary"]
fig, ax = plt.subplots(8, 6, figsize=(9, 12.5))
for gi, g in enumerate(["Quantum", "Classical"]):
    d = torch.load(f"analysis/synth_full_f1.00_{g}.pt"); imgs, y = d["imgs"], d["y"]
    for c in range(4):
        sel = imgs[y == c][:6]
        for j in range(6):
            a = ax[gi * 4 + c, j]; a.imshow((sel[j, 0] * 0.5 + 0.5).clamp(0, 1), cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
            if j == 0: a.set_ylabel(f"+{g}\n{LABELS[c]}", fontsize=8)
fig.suptitle("Synthetic images, seed 0, 100 % labels (6 per intended class)", fontsize=10)
plt.tight_layout(); plt.savefig("analysis/synth_grid_f1.00.png", dpi=110)
