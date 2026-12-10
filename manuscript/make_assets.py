"""Tables (manuscript_data.json) and figures for the Paper 5 manuscript, computed from the raw v1 and v2 results.
Run from rerun/:  python manuscript/make_assets.py"""
import json, glob, numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, wilcoxon, t as tdist
OUT = "manuscript/assets"; import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
COL = {"Real-only": "#257de0", "+Classical": "#f47230", "+Quantum": "#00b894"}; MK = {"Real-only": "o", "+Classical": "s", "+Quantum": "^"}
FR = [0.05, 0.10, 0.25, 1.00]; FL = {0.05: "5 %", 0.10: "10 %", 0.25: "25 %", 1.00: "100 %"}
RUN = {"v1": ("results/runs.csv", "results/generators.csv"), "v2": ("results_v2/runs.csv", "results_v2/generators.csv")}
R = {v: pd.read_csv(a) for v, (a, b) in RUN.items()}; G = {v: pd.read_csv(b) for v, (a, b) in RUN.items()}
f3 = lambda x: f"{x:.3f}"; ms = lambda m, s: f"{m:.3f} ± {s:.3f}"
def fp(p): return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
D = {}

# ---------------- classification table
rows = []
for v in ["v1", "v2"]:
    for f in FR:
        s = R[v][R[v].fraction == f]; n_lab = int(s.n_labelled.iloc[0])
        row = [v.upper(), f"{FL[f]} ({n_lab:,})"]
        for c in ["Real-only", "+Classical", "+Quantum"]:
            x = s[s.condition == c]; row.append(ms(x.test_acc.mean(), x.test_acc.std()))
        for c in ["Real-only", "+Classical", "+Quantum"]:
            x = s[s.condition == c]; row.append(f3(x.test_macro_f1.mean()))
        rows.append(row)
D["classification"] = rows
D["auc_range"] = [round(min(R[v].test_macro_auc.min() for v in R), 3), round(max(R[v].test_macro_auc.max() for v in R), 3)]
D["ratio"] = {f: round(R["v1"][(R["v1"].fraction == f) & (R["v1"].condition == "+Quantum")].eval("n_synth / n_real_balanced").mean(), 2) for f in FR}
D["n_real_bal"] = {f: int(R["v1"][R["v1"].fraction == f].n_real_balanced.iloc[0]) for f in FR}
D["steps"] = {f: R["v1"][R["v1"].fraction == f].groupby("condition").steps.first().to_dict() for f in FR}

# ---------------- paired tests (accuracy), Holm over the 12 tests of each run
def paired(Rv):
    out = []
    for f in FR:
        P = Rv[Rv.fraction == f].pivot(index="seed", columns="condition", values="test_acc")
        for a, b in [("+Quantum", "Real-only"), ("+Classical", "Real-only"), ("+Quantum", "+Classical")]:
            d = (P[a] - P[b]).values; n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
            out.append(dict(fraction=f, comp=f"{a} vs {b}", m=m, lo=m - q * se, hi=m + q * se, p=ttest_rel(P[a], P[b]).pvalue,
                            w=wilcoxon(P[a], P[b]).pvalue if (d != 0).any() else 1.0, wins=int((d > 0).sum())))
    T = pd.DataFrame(out).sort_values("p").reset_index(drop=True); k = len(T)
    T["holm"] = np.minimum(1, np.maximum.accumulate((k - np.arange(k)) * T.p.values))
    return T.sort_values(["fraction", "comp"]).reset_index(drop=True)
PT = {v: paired(R[v]) for v in R}
rows = []
for f in FR:
    for comp in ["+Quantum vs Real-only", "+Classical vs Real-only", "+Quantum vs +Classical"]:
        r = [FL[f], comp.replace("+", "")]
        for v in ["v1", "v2"]:
            x = PT[v][(PT[v].fraction == f) & (PT[v].comp == comp)].iloc[0]
            r += [f"{x.m * 100:+.1f} [{x.lo * 100:+.1f}, {x.hi * 100:+.1f}]", f"{x.wins}/5", fp(x.p), fp(x.holm)]
        rows.append(r)
D["paired"] = rows
D["paired_min"] = {v: {"p": round(PT[v].p.min(), 3), "holm": round(PT[v].holm.min(), 2)} for v in PT}
pooled = {}
for v in R:
    for comp in ["+Quantum vs Real-only", "+Classical vs Real-only", "+Quantum vs +Classical"]:
        a, b = comp.split(" vs "); d = []
        for f in FR:
            P = R[v][R[v].fraction == f].pivot(index="seed", columns="condition", values="test_acc"); d += list(P[a] - P[b])
        d = np.array(d); pooled[f"{v} {comp}"] = {"mean_pts": round(d.mean() * 100, 2), "wins": int((d > 0).sum())}
D["pooled"] = pooled
D["ece_holm_min"] = {}
for v in R:
    t = []
    for f in FR:
        P = R[v][R[v].fraction == f].pivot(index="seed", columns="condition", values="test_ece")
        for a, b in [("+Quantum", "Real-only"), ("+Classical", "Real-only"), ("+Quantum", "+Classical")]: t.append(ttest_rel(P[a], P[b]).pvalue)
    t = np.sort(t); D["ece_holm_min"][v] = round(float(np.min(np.minimum(1, np.maximum.accumulate((12 - np.arange(12)) * t)))), 2)

# ---------------- generator table
rows = []; gtests = {}
for v in ["v1", "v2"]:
    for f in FR:
        s = G[v][G[v].fraction == f]; q, c = s[s.generator == "+Quantum"].sort_values("seed"), s[s.generator == "+Classical"].sort_values("seed")
        r = [v.upper(), FL[f]]
        for met in ["pixel_std", "global_ssim", "class_fidelity"]:
            r.append(f"{q[met].mean():.3f} / {c[met].mean():.3f}")
            gtests[f"{v} {f} {met}"] = {"p": round(ttest_rel(q[met].values, c[met].values).pvalue, 4), "q_lower": int((q[met].values < c[met].values).sum())}
        r.append(ms(q.recon_fidelity_test.mean(), q.recon_fidelity_test.std()) if v == "v2" else "–")
        r.append(f"{q.gan_seconds.mean():.0f} / {c.gan_seconds.mean():.0f}")
        rows.append(r)
D["generators"] = rows; D["gen_tests"] = gtests
D["recon_mse"] = {f: round(G["v2"][(G["v2"].fraction == f) & (G["v2"].generator == "+Quantum")].recon_mse_test.mean(), 3) for f in FR}
D["vae_seconds"] = round(G["v2"].vae_seconds.mean(), 0)
D["test_shares"] = json.load(open("analysis_v2/v1_vs_v2.json"))["test_class_shares"]
D["fid_check"] = json.load(open("analysis/fidelity_check.json")) if os.path.exists("analysis/fidelity_check.json") else None
D["params"] = {v: G[v].groupby("generator").params.first().to_dict() for v in G}

# ---------------- reproducibility
a = R["v1"][R["v1"].condition == "Real-only"].set_index(["seed", "fraction"]).sort_index().test_acc
b = R["v2"][R["v2"].condition == "Real-only"].set_index(["seed", "fraction"]).sort_index().test_acc
d = (b - a) * 100; agree = []
for fn in sorted(glob.glob("results/pred_s*_Real-only.npz")):
    agree.append((np.load(fn)["p"].argmax(1) == np.load(fn.replace("results", "results_v2"))["p"].argmax(1)).mean())
D["repro"] = {"identical": int((d.abs() < 1e-9).sum()), "mean_abs": round(d.abs().mean(), 2), "sd": round(d.std(), 2), "max_abs": round(d.abs().max(), 2),
              "agree_mean": round(float(np.mean(agree)), 3), "agree_min": round(float(np.min(agree)), 3),
              "seed_sd_mean_pts": round(R["v1"][R["v1"].condition == "Real-only"].groupby("fraction").test_acc.std().mean() * 100, 2)}
json.dump(D, open(f"{OUT}/manuscript_data.json", "w"), indent=1, default=float)

def save(fig, name): fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 1: pipeline schematic
fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off"); ax.set_xlim(-2, 104); ax.set_ylim(-1, 37)
def box(x, y, w, h, t, fc="#f2f2f2", ec="#666666"):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.2, color="#191919", linespacing=1.3)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1))
box(0, 12, 15, 12, "Labelled subset\n(5, 10, 25 or\n100 %) of the\nBRISC training set")
box(20, 12, 16, 12, "β-VAE encoder\n128 × 128 image\n→ latent z\n(16-d or 64-d)")
box(41, 25, 18, 10, "Quantum generator\n4 qubits, depth 2\n+ classical head", fc="#e0f5f0", ec="#00b894")
box(41, 1, 18, 10, "Classical generator\nnoise + label\n→ same head", fc="#fdebe0", ec="#f47230")
box(64, 12, 15, 12, "cWGAN-GP\ncritic on (z, y);\ndecoder gives\n300 images/class")
box(84, 12, 19, 12, "ResNet-18 on real,\nreal + classical or\nreal + quantum\nimages → test set")
arr(15.6, 18, 19.4, 18); arr(36.6, 20, 40.4, 28); arr(36.6, 16, 40.4, 8); arr(59.6, 30, 63.4, 21); arr(59.6, 6, 63.4, 15); arr(79.6, 18, 83.4, 18)
ax.text(50, 18, "4-d noise + class label", ha="center", va="center", fontsize=6, color="#666666")
save(fig, "fig1_pipeline")

# ---------------- Fig 2: accuracy vs fraction, v1 and v2
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, v in zip(axs, ["v1", "v2"]):
    for cond, off in zip(COL, [-0.13, 0, 0.13]):
        s = R[v][R[v].condition == cond]; mu = s.groupby("fraction").test_acc.mean(); sd = s.groupby("fraction").test_acc.std(); x = np.arange(4) + off
        ax.scatter(np.repeat(x, 5) + np.tile(np.linspace(-0.03, 0.03, 5), 4), s.sort_values(["fraction", "seed"]).test_acc, s=7, color=COL[cond], alpha=0.35, linewidths=0)
        ax.errorbar(x, mu.values, yerr=sd.values, color=COL[cond], marker=MK[cond], ms=5, lw=2, capsize=0, label=cond)
    ax.set_xticks(range(4)); ax.set_xticklabels([FL[f] for f in FR]); ax.set_xlabel("Labelled training data used")
    ax.set_title("Run 1 (original pipeline)" if v == "v1" else "Run 2 (stronger VAE)", fontsize=9); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
axs[0].set_ylabel("Test accuracy"); axs[1].legend(frameon=False, loc="lower right"); fig.tight_layout(); save(fig, "fig2_accuracy")

# ---------------- Fig 3: paired differences, v1 and v2
comps = ["+Quantum vs Real-only", "+Classical vs Real-only", "+Quantum vs +Classical"]; cc = ["#00b894", "#f47230", "#6a4ce2"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, v in zip(axs, ["v1", "v2"]):
    for j, (comp, col) in enumerate(zip(comps, cc)):
        s = PT[v][PT[v].comp == comp].sort_values("fraction"); x = np.arange(4) + (j - 1) * 0.22
        ax.errorbar(x, s.m * 100, yerr=[(s.m - s.lo) * 100, (s.hi - s.m) * 100], fmt="o", color=col, ms=4.5, lw=1.8, capsize=0, label=comp)
    ax.axhline(0, color="#666666", lw=1); ax.set_xticks(range(4)); ax.set_xticklabels([FL[f] for f in FR]); ax.set_xlabel("Labelled training data used")
    ax.set_title("Run 1 (original pipeline)" if v == "v1" else "Run 2 (stronger VAE)", fontsize=9); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
axs[0].set_ylabel("Accuracy difference (points)"); axs[1].legend(frameon=False, fontsize=7, loc="lower right"); fig.tight_layout(); save(fig, "fig3_paired")

# ---------------- Fig 4: generator diagnostics
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
for ax, met, lab in zip(axs, ["pixel_std", "global_ssim", "class_fidelity"], ["Pixel SD (higher = more varied)", "Pairwise SSIM (higher = less varied)", "Class fidelity"]):
    for v, ls, mfc in [("v1", "--", "white"), ("v2", "-", None)]:
        for cond, off in zip(["+Classical", "+Quantum"], [-0.08, 0.08]):
            s = G[v][G[v].generator == cond]; mu = s.groupby("fraction")[met].mean(); sd = s.groupby("fraction")[met].std()
            ax.errorbar(np.arange(4) + off, mu.values, yerr=sd.values, color=COL[cond], marker=MK[cond], ms=4.5, lw=1.6, ls=ls, capsize=0,
                        mfc=mfc or COL[cond], label=f"{cond}, run {v[1]}")
    if met == "class_fidelity":
        ax.axhline(0.25, color="#666666", lw=1, ls=":"); ax.text(-0.35, 0.235, "chance", fontsize=6, color="#666666", ha="left", va="top")
        rf = G["v2"][G["v2"].generator == "+Quantum"].groupby("fraction").recon_fidelity_test
        ax.errorbar(np.arange(4), rf.mean().values, yerr=rf.std().values, color="#666666", marker="D", ms=4, lw=1.4, ls="-.", capsize=0, label="VAE recon., run 2")
    ax.set_xticks(range(4)); ax.set_xticklabels([FL[f] for f in FR], fontsize=7); ax.set_title(lab, fontsize=8.5); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
h, l = axs[2].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
fig.supxlabel("Labelled training data used", fontsize=8.5, y=0.07); fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "fig4_generators")

# ---------------- Fig 5: example images (seed 0, 100 % labels)
e = torch.load("results_v2/synth_examples_f1.00.pt", weights_only=False)
v1q = torch.load("analysis/synth_full_f1.00_Quantum.pt"); v1c = torch.load("analysis/synth_full_f1.00_Classical.pt")
LAB = ["Glioma", "Meningioma", "No tumour", "Pituitary"]; k = 2
rows_ = [("Real test image", e["test_real"], e["test_labels"]), ("Run 2 VAE\nreconstruction", e["test_recon"], e["test_labels"]),
         ("Run 2\n+Quantum", e["+Quantum"], e["labels"]), ("Run 2\n+Classical", e["+Classical"], e["labels"]),
         ("Run 1\n+Quantum", v1q["imgs"], v1q["y"]), ("Run 1\n+Classical", v1c["imgs"], v1c["y"])]
fig, ax = plt.subplots(len(rows_), 4 * k, figsize=(7.2, 5.9))
for r, (name, X, Y) in enumerate(rows_):
    for c in range(4):
        sel = X[Y == c][:k]
        for j in range(k):
            a_ = ax[r, c * k + j]; a_.imshow((sel[j, 0] * 0.5 + 0.5).clamp(0, 1), cmap="gray", vmin=0, vmax=1); a_.set_xticks([]); a_.set_yticks([])
            for sp in a_.spines.values(): sp.set_visible(False)
            if r == 0 and j == 0: a_.set_title(LAB[c], fontsize=8, loc="left")
            if c == 0 and j == 0: a_.set_ylabel(name, fontsize=7)
fig.tight_layout(h_pad=0.3, w_pad=0.2); save(fig, "fig5_examples")

# ---------------- Fig 6: reproducibility of the Real-only arm
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for f, mk in zip(FR, ["o", "s", "^", "D"]):
    ax.scatter(a.xs(f, level="fraction"), b.xs(f, level="fraction"), s=22, marker=mk, color="#257de0", alpha=0.85, label=FL[f], linewidths=0)
lo, hi = 0.76, 0.99; ax.plot([lo, hi], [lo, hi], color="#666666", lw=1); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Run 1 test accuracy (Real-only)"); ax.set_ylabel("Run 2 test accuracy (Real-only)"); ax.legend(frameon=False, fontsize=7, title="Labelled data", title_fontsize=7)
ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); save(fig, "fig6_reproducibility")
print(json.dumps({k_: D[k_] for k_ in ["paired_min", "pooled", "repro", "ece_holm_min", "auc_range", "ratio", "n_real_bal", "steps", "recon_mse", "vae_seconds", "params"]}, indent=1, default=float))
print({k_: v_ for k_, v_ in gtests.items() if v_["p"] < 0.1})

# ---------------- supplementary: AUC, ECE, per-class F1
rows = []
for v in ["v1", "v2"]:
    for f in FR:
        for c in ["Real-only", "+Classical", "+Quantum"]:
            x = R[v][(R[v].fraction == f) & (R[v].condition == c)]
            rows.append([v.upper(), FL[f], c, f"{x.test_macro_auc.mean():.3f}", f"{x.test_ece.mean():.3f}"] +
                        [f"{x[f'test_f1_{l}'].mean():.3f}" for l in ["glioma", "meningioma", "no_tumor", "pituitary"]])
D["supp_metrics"] = rows
json.dump(D, open(f"{OUT}/manuscript_data.json", "w"), indent=1, default=float)
print("supp rows", len(rows))
