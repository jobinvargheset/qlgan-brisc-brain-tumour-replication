"""Quantum-circuit analysis and 3D figures for the Paper 5 manuscript.
Run from rerun/:  python manuscript/make_quantum_assets.py
- The circuit functions are taken verbatim from qlgan_rerun_v2.py (exec of that section), so the analysis uses the
  exact gate sequence of the experiments.
- The trained generator weights were not saved by the notebooks, so circuit-level analyses (expressibility,
  entangling capability, output geometry, Bloch vectors) are properties of the architecture: weights are drawn
  uniformly from [0, 2*pi) or at the training initialisation (N(0, 0.1^2)), and the noise follows the generator
  input (N(0, 1), clipped to [-pi, pi]; class embedding set to zero). All other figures use saved run outputs.
Outputs: manuscript/assets/figQ*.png|pdf and manuscript/assets/quantum_data.json"""
import json, math, re, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
OUT = "manuscript/assets"; torch.manual_seed(0); rng = np.random.default_rng(0)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
def save(fig, name): fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); plt.close(fig)
COLQ, COLC, COLR = "#00b894", "#f47230", "#257de0"
CLS = ["Glioma", "Meningioma", "No tumour", "Pituitary"]; CC = ["#257de0", "#f47230", "#6a4ce2", "#d6336c"]
Q = {}

# ------------------------------------------------------------------ circuit code, verbatim from the experiment
src = open("qlgan_rerun_v2.py", encoding="utf8").read()
blk = src[src.index("def _apply_1q"):src.index("# %% ------------------------------------------------------------------ check against PennyLane")]
NS = {"torch": torch, "N_QUBITS": 4, "DEPTH": 2}; exec(blk, NS)
_apply_1q, _cnot, _ry, _rz, circuit = NS["_apply_1q"], NS["_cnot"], NS["_ry"], NS["_rz"], NS["circuit"]
NQ = 4

def states(inputs, weights, depth):
    """Same gate sequence as circuit(), any depth, returns the state vectors (B, 16) in complex128."""
    B = inputs.shape[0]; st = torch.zeros((B,) + (2,) * NQ, dtype=torch.complex64); st[(slice(None),) + (0,) * NQ] = 1.0
    for i in range(NQ): st = _apply_1q(st, _ry(inputs[:, i]), i)
    for l in range(depth):
        for i in range(NQ):
            st = _apply_1q(st, _ry(weights[:, l, i, 0]), i); st = _apply_1q(st, _rz(weights[:, l, i, 1]), i)
        for i in range(NQ): st = _cnot(st, i, (i + 1) % NQ)
    return st.reshape(B, -1).to(torch.complex128)

# consistency: states() at depth 2 reproduces circuit() expectations
x = (torch.randn(64, NQ)).clamp(-math.pi, math.pi); w = torch.rand(2, NQ, 2) * 2 * math.pi
s = states(x, w.expand(64, -1, -1, -1), 2).reshape(64, *(2,) * NQ); p = s.abs() ** 2
ez = torch.stack([p.select(i + 1, 0).flatten(1).sum(1) - p.select(i + 1, 1).flatten(1).sum(1) for i in range(NQ)], 1)
Q["check_states_vs_circuit"] = float((ez - circuit(x, w).double()).abs().max())

def noise(n): return torch.randn(n, NQ).clamp(-math.pi, math.pi)

# ------------------------------------------------------------------ expressibility and entangling capability
def meyer_wallach(psi):                     # Q = 2 (1 - mean_k Tr rho_k^2)
    psi = psi.reshape(-1, *(2,) * NQ); pur = []
    for k in range(NQ):
        m = psi.movedim(k + 1, 1).reshape(psi.shape[0], 2, -1); rho = m @ m.conj().transpose(1, 2)
        pur.append((rho @ rho).diagonal(dim1=1, dim2=2).sum(-1).real)
    return (2 * (1 - torch.stack(pur, 1).mean(1))).numpy()

def expressibility(depth, n_pairs=20000, bins=75):   # KL(P_circuit(F) || P_Haar(F)), Sim et al. 2019
    w1, w2 = torch.rand(n_pairs, depth, NQ, 2) * 2 * math.pi, torch.rand(n_pairs, depth, NQ, 2) * 2 * math.pi
    a, b = states(noise(n_pairs), w1, depth), states(noise(n_pairs), w2, depth)
    f = ((a.conj() * b).sum(1).abs() ** 2).numpy(); N = 2 ** NQ
    edges = np.linspace(0, 1, bins + 1); h, _ = np.histogram(f, edges); P = h / h.sum()
    haar = (1 - edges[:-1]) ** (N - 1) - (1 - edges[1:]) ** (N - 1)
    m = P > 0; return float(np.sum(P[m] * np.log(P[m] / haar[m]))), f

DEPTHS = [1, 2, 3, 4]; expr, ent, fid2 = {}, {}, None
for L in DEPTHS:
    expr[L], f = expressibility(L)
    if L == 2: fid2 = f
    ent[L] = meyer_wallach(states(noise(5000), torch.rand(5000, L, NQ, 2) * 2 * math.pi, L))
Q["expressibility_kl"] = {L: round(expr[L], 4) for L in DEPTHS}
Q["entangling_mw"] = {L: [round(float(ent[L].mean()), 3), round(float(ent[L].std()), 3)] for L in DEPTHS}
# at the training initialisation (weights ~ N(0, 0.1^2)) the circuit is close to the encoding layer plus CNOT rings
w0 = torch.randn(5000, 2, NQ, 2) * 0.1
Q["entangling_mw_init"] = round(float(meyer_wallach(states(noise(5000), w0, 2)).mean()), 3)

# ------------------------------------------------------------------ output geometry: quantum vs classical pre-head features
def q_features(n, weights): return circuit(noise(n), weights).double().numpy()   # <Z_i>, i = 0..3
def part_ratio(X):                          # effective dimension of a point cloud (participation ratio of PCA spectrum)
    ev = np.linalg.eigvalsh(np.cov(X.T)); return float(ev.sum() ** 2 / (ev ** 2).sum())
n = 4000; pr_q, var_q, rad_q = [], [], []
for _ in range(200):
    Z = q_features(n, torch.rand(2, NQ, 2) * 2 * math.pi); pr_q.append(part_ratio(Z)); var_q.append(Z.var(0).sum())
Zc = noise(n).numpy()
Q["preheaD_participation_ratio"] = {"quantum_mean": round(float(np.mean(pr_q)), 2), "quantum_sd": round(float(np.std(pr_q)), 2),
                                    "classical": round(part_ratio(Zc), 2)}
Q["prehead_total_variance"] = {"quantum_mean": round(float(np.mean(var_q)), 3), "classical": round(float(Zc.var(0).sum()), 3)}
Zinit = q_features(n, torch.randn(2, NQ, 2) * 0.1)
Q["prehead_init"] = {"participation_ratio": round(part_ratio(Zinit), 2), "total_variance": round(float(Zinit.var(0).sum()), 3)}

# Bloch vectors of each qubit (one random weight draw), for noise inputs
wB = torch.rand(2, NQ, 2) * 2 * math.pi; psi = states(noise(1500), wB.expand(1500, -1, -1, -1), 2).reshape(-1, *(2,) * NQ)
X_, Y_, Z_ = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128), torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128), torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
bloch = []
for k in range(NQ):
    m = psi.movedim(k + 1, 1).reshape(psi.shape[0], 2, -1); rho = m @ m.conj().transpose(1, 2)
    bloch.append(torch.stack([(rho @ P).diagonal(dim1=1, dim2=2).sum(-1).real for P in (X_, Y_, Z_)], 1).numpy())
Q["bloch_length_mean"] = [round(float(np.linalg.norm(b, axis=1).mean()), 3) for b in bloch]

# ------------------------------------------------------------------ Fig Q1: circuit diagram
fig, ax = plt.subplots(figsize=(7.2, 2.3)); ax.axis("off"); ax.set_xlim(-1.4, 17.4); ax.set_ylim(-0.8, 3.8)
def gate(xc, q, t, fc="#e0f5f0", ec=COLQ):
    y = 3 - q; ax.add_patch(matplotlib.patches.FancyBboxPatch((xc - 0.45, y - 0.33), 0.9, 0.66, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.9, zorder=3))
    ax.text(xc, y, t, ha="center", va="center", fontsize=5.8, zorder=4, linespacing=1.05)
def cnot(xc, c, t):
    yc, yt = 3 - c, 3 - t; ax.plot([xc, xc], [yc, yt], color="#191919", lw=0.9, zorder=2); ax.plot(xc, yc, "o", color="#191919", ms=3.2, zorder=3)
    ax.add_patch(plt.Circle((xc, yt), 0.17, fc="white", ec="#191919", lw=0.9, zorder=3)); ax.plot([xc, xc], [yt - 0.17, yt + 0.17], color="#191919", lw=0.9, zorder=4)
for q in range(4):
    ax.plot([-0.2, 16.4], [3 - q, 3 - q], color="#666666", lw=0.8, zorder=1); ax.text(-0.35, 3 - q, f"|0⟩  q{q}", ha="right", va="center", fontsize=7)
    gate(0.6, q, f"RY\nx{q}", fc="#eaf2fc", ec=COLR); ax.text(16.9, 3 - q, f"⟨Z{q}⟩", ha="left", va="center", fontsize=7)
    ax.add_patch(matplotlib.patches.Rectangle((16.05, 3 - q - 0.25), 0.55, 0.5, fc="white", ec="#666666", lw=0.8, zorder=3))
    ax.add_patch(matplotlib.patches.Arc((16.32, 3 - q - 0.1), 0.38, 0.38, theta1=0, theta2=180, color="#666666", lw=0.7, zorder=4))
for l, x0 in enumerate([1.9, 9.0]):
    for q in range(4): gate(x0, q, f"RY\nθ{l + 1},{q}"); gate(x0 + 1.05, q, f"RZ\nφ{l + 1},{q}")
    for j, (c, t) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]): cnot(x0 + 2.35 + j * 1.0, c, t)
    ax.add_patch(matplotlib.patches.Rectangle((x0 - 0.6, -0.45), 6.35, 3.9, fc="none", ec="#999999", lw=0.8, ls="--"))
    ax.text(x0 + 2.6, 3.62, f"Layer {l + 1} (trainable)", ha="center", fontsize=7, color="#666666")
ax.text(0.6, 3.62, "Encoding", ha="center", fontsize=7, color="#666666")
ax.text(0.6, -0.72, "x = clip(ε + e_y, −π, π)", ha="center", fontsize=6.3, color="#666666")
save(fig, "figQ1_circuit")

# ------------------------------------------------------------------ Fig Q2: 3D geometry of the circuit
fig = plt.figure(figsize=(7.2, 5.6))
# (a) response surface <Z0>(x0, x1), x2 = x3 = 0, one random weight draw
ax = fig.add_subplot(2, 2, 1, projection="3d"); g = np.linspace(-math.pi, math.pi, 61); G0, G1 = np.meshgrid(g, g)
inp = torch.tensor(np.stack([G0.ravel(), G1.ravel(), np.zeros(G0.size), np.zeros(G0.size)], 1), dtype=torch.float32)
wS = torch.rand(2, NQ, 2, generator=torch.Generator().manual_seed(3)) * 2 * math.pi
Zs = circuit(inp, wS)[:, 0].numpy().reshape(G0.shape)
ax.plot_surface(G0, G1, Zs, cmap="viridis", linewidth=0, antialiased=True, alpha=0.95, rcount=61, ccount=61)
ax.set_xlabel("x₀", labelpad=-6); ax.set_ylabel("x₁", labelpad=-6); ax.set_zlabel("⟨Z₀⟩", labelpad=-6); ax.set_zlim(-1, 1)
ax.tick_params(pad=-3, labelsize=6); ax.set_zticks([-1, 0, 1]); ax.set_title("a  Circuit response surface", fontsize=8, loc="left"); ax.view_init(28, -55)
# (b) quantum pre-head features vs (c) classical pre-head features
Zq = q_features(2000, wS); Zc3 = noise(2000).numpy()
for k, (Zp, col, ttl, lim) in enumerate([(Zq, COLQ, "b  Quantum: ⟨Z₀⟩, ⟨Z₁⟩, ⟨Z₂⟩", 1.05), (Zc3, COLC, "c  Classical: ε₀, ε₁, ε₂", 3.3)]):
    ax = fig.add_subplot(2, 2, 2 + k, projection="3d")
    ax.scatter(Zp[:, 0], Zp[:, 1], Zp[:, 2], s=2.2, color=col, alpha=0.55, linewidths=0, depthshade=True)
    r = [-1, 1]
    for a in r:
        for b in r:
            ax.plot(r, [a, a], [b, b], color="#999999", lw=0.5); ax.plot([a, a], r, [b, b], color="#999999", lw=0.5); ax.plot([a, a], [b, b], r, color="#999999", lw=0.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); ax.tick_params(pad=-3, labelsize=6)
    tk = [-1, 0, 1] if lim < 2 else [-3, 0, 3]; ax.set_xticks(tk); ax.set_yticks(tk); ax.set_zticks(tk)
    ax.set_title(ttl, fontsize=8, loc="left"); ax.view_init(22, -50)
# (d) Bloch sphere, qubit 0 and qubit 2
ax = fig.add_subplot(2, 2, 4, projection="3d"); u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#cccccc", lw=0.3)
for k, col in [(0, COLQ), (2, "#6a4ce2")]:
    b = bloch[k][:700]; ax.scatter(b[:, 0], b[:, 1], b[:, 2], s=2.5, color=col, alpha=0.6, linewidths=0, label=f"qubit {k} (mean |r| = {np.linalg.norm(bloch[k], axis=1).mean():.2f})")
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_box_aspect((1, 1, 1)); ax.tick_params(pad=-3, labelsize=6)
[ax.set_xticks([-1, 0, 1]), ax.set_yticks([-1, 0, 1]), ax.set_zticks([-1, 0, 1])]
ax.set_xlabel("X", labelpad=-7); ax.set_ylabel("Y", labelpad=-7); ax.set_zlabel("Z", labelpad=-7)
ax.set_title("d  Single-qubit Bloch vectors", fontsize=8, loc="left"); ax.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(-0.05, 0.98), markerscale=4)
fig.tight_layout(); save(fig, "figQ2_geometry3d")

# ------------------------------------------------------------------ Fig Q3: expressibility, entanglement, effective dimension
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
ax = axs[0]; N = 16; ff = np.linspace(0, 1, 200)
ax.hist(fid2, bins=75, range=(0, 1), density=True, color=COLQ, alpha=0.6, label="Circuit, depth 2")
ax.plot(ff, (N - 1) * (1 - ff) ** (N - 2), color="#191919", lw=1.2, label="Haar random")
ax.set_xlim(0, 0.6); ax.set_xlabel("State fidelity |⟨ψ|ψ′⟩|²"); ax.set_ylabel("Density"); ax.legend(frameon=False, fontsize=6, loc="upper right")
ax.set_title("a  Fidelity distribution", fontsize=8, loc="left")
ax = axs[1]; ax2 = ax.twinx()
ax.plot(DEPTHS, [expr[L] for L in DEPTHS], "o-", color=COLQ, lw=1.6, ms=4, label="Expressibility (KL, lower = more expressive)")
ax2.errorbar(DEPTHS, [ent[L].mean() for L in DEPTHS], yerr=[ent[L].std() for L in DEPTHS], fmt="s--", color="#6a4ce2", lw=1.4, ms=4, capsize=0, label="Entangling capability (Meyer–Wallach)")
ax.axvline(2, color="#999999", lw=0.8, ls=":"); ax.set_xticks(DEPTHS); ax.set_xlabel("Circuit depth (layers)")
ax.set_ylabel("KL divergence", color=COLQ); ax2.set_ylabel("Meyer–Wallach Q", color="#6a4ce2"); ax2.set_ylim(0, 1)
ax.legend([ax.lines[0], ax2.containers[0]], ["Expressibility (KL to Haar)", "Entangling capability"], frameon=False, fontsize=6, loc="center right")
ax.set_title("b  Depth scan (used: depth 2)", fontsize=8, loc="left")
for a_ in (ax, ax2): a_.spines["top"].set_visible(False)
ax = axs[2]
ax.hist(pr_q, bins=25, color=COLQ, alpha=0.7, label="Quantum ⟨Z⟩ (200 weight draws)")
ax.axvline(Q["preheaD_participation_ratio"]["classical"], color=COLC, lw=1.8, label="Classical noise")
ax.axvline(Q["prehead_init"]["participation_ratio"], color="#191919", lw=1.2, ls="--", label="Quantum, at initialisation")
ax.set_xlabel("Effective dimension of the 4-d\nfeatures entering the head"); ax.set_ylabel("Count"); ax.set_ylim(0, 42); ax.legend(frameon=False, fontsize=6, loc="upper left")
ax.set_title("c  Noise compression", fontsize=8, loc="left"); ax.set_xlim(1, 4.2)
for a_ in axs: a_.spines["top"].set_visible(False)
axs[0].spines["right"].set_visible(False); axs[2].spines["right"].set_visible(False)
fig.tight_layout(); save(fig, "figQ3_expressibility")

# ------------------------------------------------------------------ Fig Q4: 3D landscape of paired accuracy differences
R = {v: pd.read_csv(f) for v, f in [("v1", "results/runs.csv"), ("v2", "results_v2/runs.csv")]}
FR = [0.05, 0.10, 0.25, 1.00]; FL = ["5 %", "10 %", "25 %", "100 %"]
comps = [("+Quantum", "Real-only", "Q − R", COLQ), ("+Classical", "Real-only", "C − R", COLC), ("+Quantum", "+Classical", "Q − C", "#6a4ce2")]
fig = plt.figure(figsize=(7.2, 3.3)); land = {}
for k, v in enumerate(["v1", "v2"]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d"); land[v] = {}
    for j, (a, b, lab, col) in enumerate(comps):
        for i, f in enumerate(FR):
            P = R[v][R[v].fraction == f].pivot(index="seed", columns="condition", values="test_acc"); d = float((P[a] - P[b]).mean() * 100)
            land[v][f"{lab} {FL[i]}"] = round(d, 2)
            ax.bar3d(i - 0.3, j - 0.3, min(0, d), 0.6, 0.6, abs(d), color=col, alpha=0.85 if d < 0 else 0.55, edgecolor="#ffffff", linewidth=0.3, shade=True)
    xx, yy = np.meshgrid([-0.5, 3.5], [-0.5, 2.5]); ax.plot_surface(xx, yy, np.zeros_like(xx), color="#999999", alpha=0.15)
    ax.set_xticks(range(4)); ax.set_xticklabels(FL, fontsize=6); ax.set_yticks(range(3)); ax.set_yticklabels([c[2] for c in comps], fontsize=6)
    ax.set_zlim(-5, 4.5); ax.set_zlabel("Δ accuracy (points)", fontsize=7, labelpad=-4); ax.tick_params(pad=-3, labelsize=6); ax.view_init(24, -58)
    ax.set_title(("a  Run 1 (original pipeline)" if v == "v1" else "b  Run 2 (stronger VAE)"), fontsize=8, loc="left")
Q["landscape_pts"] = land
fig.tight_layout(); save(fig, "figQ4_landscape3d")

# ------------------------------------------------------------------ Fig Q5: 3D feature space of the Real-only ResNet-18
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.conv1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.bn1 = nn.BatchNorm2d(o)
        s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.bn2 = nn.BatchNorm2d(o)
        s.downsample = nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o)) if (st != 1 or i != o) else None
    def forward(s, x):
        r = x if s.downsample is None else s.downsample(x); return F.relu(s.bn2(s.conv2(F.relu(s.bn1(s.conv1(x))))) + r)
class ResNet18(nn.Module):
    def __init__(s, nc=4):
        super().__init__(); s.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); s.bn1 = nn.BatchNorm2d(64); s.maxpool = nn.MaxPool2d(3, 2, 1)
        s.layer1 = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1)); s.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128, 1))
        s.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256, 1)); s.layer4 = nn.Sequential(Block(256, 512, 2), Block(512, 512, 1)); s.fc = nn.Linear(512, nc)
    def feats(s, x):
        x = s.maxpool(F.relu(s.bn1(s.conv1(x)))); x = s.layer4(s.layer3(s.layer2(s.layer1(x)))); return torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
def prep(imgs): x = F.interpolate((imgs * 0.5 + 0.5).clamp(0, 1).repeat(1, 3, 1, 1), size=(224, 224), mode="bilinear", align_corners=False); return (x - MEAN) / STD
m = ResNet18(); m.load_state_dict(torch.load("results_v2/realonly_s0_f1.pt", map_location="cpu")); m.eval(); torch.set_num_threads(8)
e = torch.load("results_v2/synth_examples_f1.00.pt", weights_only=False)
srcs = [("Real test image", e["test_real"], e["test_labels"], "o"), ("VAE reconstruction", e["test_recon"], e["test_labels"], "s"),
        ("+Quantum synthetic", e["+Quantum"], e["labels"], "^"), ("+Classical synthetic", e["+Classical"], e["labels"], "D")]
with torch.no_grad(): FE = {n_: m.feats(prep(X)).numpy() for n_, X, _, _ in srcs}
mu = FE["Real test image"].mean(0); U, S, Vt = np.linalg.svd(FE["Real test image"] - mu, full_matrices=False); W = Vt[:3].T
Q["pca_real_var_explained_3"] = round(float((S[:3] ** 2).sum() / (S ** 2).sum()), 3)
cent = np.stack([FE["Real test image"][e["test_labels"].numpy() == c].mean(0) for c in range(4)])
fs = {}
for n_, X, Y, _ in srcs:
    d = ((FE[n_][:, None, :] - cent[None]) ** 2).sum(-1); fs[n_] = {"nearest_real_centroid_is_own_class": round(float((d.argmin(1) == Y.numpy()).mean()), 3),
        "mean_dist_to_own_real_centroid": round(float(np.sqrt(d[np.arange(len(Y)), Y.numpy()]).mean()), 2)}
Q["feature_space_seed0_f100"] = fs
fig = plt.figure(figsize=(7.2, 3.6))
for k, keep in enumerate([["Real test image", "VAE reconstruction"], ["Real test image", "+Quantum synthetic", "+Classical synthetic"]]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    for n_, X, Y, mk in srcs:
        if n_ not in keep: continue
        Pz = (FE[n_] - mu) @ W; yy = Y.numpy()
        for c in range(4):
            sel = yy == c; ax.scatter(Pz[sel, 0], Pz[sel, 1], Pz[sel, 2], s=9 if n_ == "Real test image" else 12, marker=mk, color=CC[c],
                                      alpha=0.85 if n_ == "Real test image" else 0.6, edgecolors="white" if n_ == "Real test image" else "none", linewidths=0.3)
    ax.set_xlabel("PC1", labelpad=-7); ax.set_ylabel("PC2", labelpad=-7); ax.set_zlabel("PC3", labelpad=-7); ax.tick_params(pad=-3, labelsize=5.5); ax.view_init(20, -60)
    ax.set_title("a  Real test images and their VAE reconstructions" if k == 0 else "b  Real test images and synthetic images", fontsize=8, loc="left")
from matplotlib.lines import Line2D
h = [Line2D([], [], ls="", marker="o", color=CC[c], label=CLS[c]) for c in range(4)] + [Line2D([], [], ls="", marker=mk, color="#666666", mfc="none" if i else "#666666", label=n_) for i, (n_, _, _, mk) in enumerate(srcs)]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, "figQ5_featurespace3d")

json.dump(Q, open(f"{OUT}/quantum_data.json", "w"), indent=1, default=float)
print(json.dumps(Q, indent=1, default=float))
