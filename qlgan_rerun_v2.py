# %% [markdown]
# # Quantum-latent GAN augmentation for brain-tumour MRI (BRISC 2025): v2, stronger VAE
#
# **Why v2.** The first rerun (v1, 5 Dec 2026) found that neither generator produced class-informative images:
# the Real-only classifier put 98-100 % of the synthetic images in one class (class fidelity 0.25, i.e. chance).
# The decoded images were blurry average heads. The cause was the VAE (16-dim latent, 5 epochs; at 5 % labels
# that is only about 20 optimiser steps). v2 asks whether the v1 result still holds when the generative pipeline
# is stronger. **These changes were fixed on 6 Dec 2026, before any v2 result was seen:**
#
# | | v1 | v2 |
# |---|---|---|
# | VAE latent size | 16 | **64** |
# | VAE training | 5 epochs (about 20-375 steps) | **3,000 steps** at every fraction, batch 64, cosine lr 1e-3 to 1e-5, random flips |
# | Latents given to the GAN | raw encoder means | **standardised per dimension** (mean 0, SD 1); generator output is de-standardised before decoding |
# | GAN training | 5 epochs (about 20-375 generator steps) | **2,000 generator steps** (n_critic 5) at every fraction |
# | Generator heads | Linear(8,64), ReLU, Linear(64,16) | Linear(8,64), ReLU, Linear(64,**64**); both generators change equally |
# | New diagnostic | none | **reconstruction fidelity**: accuracy of the Real-only classifier on VAE reconstructions of the 1,000 test images (the ceiling for class fidelity), plus reconstruction MSE |
# | Saved examples | 16 images, all glioma (bug) | 16 per class per generator, plus test reconstructions |
#
# Everything else is unchanged from v1: the 4-qubit depth-2 circuit, 4-dim noise, beta = 1e-3, lambda = 10,
# lr 1e-4, betas (0.5, 0.9), 300 synthetic images per class, the ResNet-18 classifier and its training, 5 seeds,
# the 4 fractions, the splits, the metrics and the statistics. The Real-only arm runs the same code with the same
# seeds as v1, so it also serves as a reproducibility check. Output goes to `/kaggle/working/results_v2/`.
#
# *v1 description, kept for reference.* The rerun extends the original Kaggle notebook
# `nirmalgaud/brain-tumor-class-quantum-latent` and makes these changes:
#
# 1. **Test set.** Results are reported on the **official BRISC 2025 test split** (1,000 images). The best epoch is
#    still chosen on a validation split (20 % of the official training images).
# 2. **Seeds.** 5 seeds (0–4). For every seed the VAE and both generators are **retrained**, not only the
#    classifier.
# 3. **Labelled-data fractions.** Each seed is run at 5 %, 10 %, 25 % and 100 % of the labelled training pool
#    (stratified). The VAE and GANs see only that labelled subset.
# 4. **Image quality.** Besides diversity (pixel SD, global SSIM), the notebook measures class fidelity: the share
#    of synthetic images that the Real-only classifier assigns to their intended class.
# 5. **Simulator.** The 4-qubit, depth-2 circuit is simulated exactly as a batched state vector in PyTorch. It runs
#    on the GPU with autograd, which gives exact gradients. A check cell compares it with PennyLane.
#
# In v1 the model architecture and the hyperparameters were unchanged from the original notebook:
# - β-VAE: 16-dimensional latent space, β = 1e-3, 5 epochs;
# - cWGAN-GP: λ = 10, n_critic = 5, lr = 1e-4, betas (0.5, 0.9), 5 epochs;
# - 300 synthetic images per class;
# - classifier: ResNet-18 (ImageNet weights), AdamW with lr = 1e-4, batch size 32;
# - generators: 1,648 parameters (quantum) and 1,632 parameters (classical); in v2, 4,768 and 4,752.
#
# **Output.** Every result is appended to `/kaggle/working/results_v2/`. A rerun skips any (seed, fraction) unit that
# has already finished, so the notebook can be restarted.
#
# **Run settings.** Kaggle → Settings → Accelerator: **GPU T4 x2** or **P100**. Internet: on (only needed for the
# PennyLane check). Input: add the dataset "BRISC 2025".

# %%
import os, sys, json, time, math, glob, random, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
warnings.filterwarnings("ignore")

SMOKE = os.environ.get("QLGAN_SMOKE") == "1"          # local test on tiny fake data
DATA_ROOT = os.environ.get("QLGAN_DATA", "")
OUT = os.environ.get("QLGAN_OUT", "/kaggle/working/results_v2")
os.makedirs(OUT, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [0, 1, 2, 3, 4]
FRACTIONS = [0.05, 0.10, 0.25, 1.00]
CONDITIONS = ["Real-only", "+Classical", "+Quantum"]
LATENT_DIM, BETA_VAE, N_QUBITS, DEPTH = 64, 1e-3, 4, 2          # v2: latent 16 -> 64
VAE_STEPS, GAN_STEPS, N_CRITIC, N_SYNTH = 3000, 2000, 5, 300     # v2: fixed step budgets instead of 5 epochs
CLF_EPOCHS, CLF_MIN_STEPS, IMG = 5, 500, 224
N_EXAMPLES = 16                                                  # saved synthetic examples per class (seed 0)
if SMOKE:
    SEEDS, FRACTIONS = [0], [0.5, 1.0]
    VAE_STEPS, GAN_STEPS, N_SYNTH, CLF_EPOCHS, CLF_MIN_STEPS, IMG, N_EXAMPLES = 6, 4, 8, 1, 4, 64, 4
print("device", device, "| smoke" if SMOKE else "")

# %% ------------------------------------------------------------------ data
def find_root():
    if DATA_ROOT: return DATA_ROOT
    hits = glob.glob("/kaggle/input/**/classification_task", recursive=True)
    if not hits: raise FileNotFoundError("Add the BRISC 2025 dataset as notebook input.")
    return hits[0]

def read_split(folder):
    rows = []
    for lab in sorted(os.listdir(folder)):
        d = os.path.join(folder, lab)
        if os.path.isdir(d):
            rows += [(os.path.join(d, f), lab) for f in sorted(os.listdir(d)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    return pd.DataFrame(rows, columns=["image_path", "label"])

ROOT = find_root()
pool_df, test_df = read_split(os.path.join(ROOT, "train")), read_split(os.path.join(ROOT, "test"))
LABELS = sorted(pool_df["label"].unique()); L2I = {l: i for i, l in enumerate(LABELS)}; NC = len(LABELS)
train_pool, val_df = train_test_split(pool_df, test_size=0.2, stratify=pool_df["label"], random_state=42)
print("train pool", len(train_pool), "| val", len(val_df), "| test", len(test_df), "| classes", LABELS)
print(test_df["label"].value_counts().to_string())

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
try:
    from torchvision import transforms as T, models
    tf_train = T.Compose([T.Resize((IMG, IMG)), T.RandomHorizontalFlip(), T.RandomRotation(10), T.ColorJitter(0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
    tf_eval = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])
    tf_vae = T.Compose([T.Resize((128, 128)), T.Grayscale(), T.ToTensor(), T.Normalize([0.5], [0.5])])
    HAVE_TV = True
except ImportError:                                      # only in the local smoke test
    HAVE_TV = False
    def _tf(size, gray=False, norm=True):
        def f(img):
            img = img.convert("L" if gray else "RGB").resize((size, size))
            x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
            x = x[None] if gray else x.permute(2, 0, 1)
            if gray: return (x - 0.5) / 0.5
            return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        return f
    tf_train = tf_eval = _tf(IMG); tf_vae = _tf(128, gray=True)

class ImgDS(Dataset):
    def __init__(self, df, tf): self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        img = Image.open(self.df.loc[i, "image_path"]).convert("RGB")
        return self.tf(img), torch.tensor(L2I[self.df.loc[i, "label"]])

class SynthDS(Dataset):
    """Decoded VAE images in [-1, 1], 1x128x128 -> 3xIMGxIMG, ImageNet normalisation."""
    def __init__(self, imgs, labels): self.imgs, self.labels = imgs, labels.long()
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        x = (self.imgs[i] * 0.5 + 0.5).clamp(0, 1).repeat(3, 1, 1)
        x = F.interpolate(x[None], size=(IMG, IMG), mode="bilinear", align_corners=False)[0]
        return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None], self.labels[i]

def labelled_subset(frac, seed):
    if frac >= 1.0: return train_pool.copy()
    sub, _ = train_test_split(train_pool, train_size=frac, stratify=train_pool["label"], random_state=seed)
    return sub

def balance(df, seed):
    m = df["label"].value_counts().max()
    return pd.concat([df[df["label"] == l].sample(n=m, replace=True, random_state=seed) for l in LABELS]).reset_index(drop=True)

NW = 2 if (device.type == "cuda") else 0
def loader(ds, shuffle, bs=32): return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=NW, pin_memory=device.type == "cuda")

# %% ------------------------------------------------------------------ quantum circuit (exact batched state vector)
def _apply_1q(state, U, q):
    """state: (B,2,2,2,2) complex; U: (B,2,2) or (2,2); acts on qubit q (axis q+1)."""
    s = state.movedim(q + 1, -1)
    s = torch.einsum("bij,b...j->b...i", U, s) if U.dim() == 3 else torch.einsum("ij,b...j->b...i", U, s)
    return s.movedim(-1, q + 1)

def _cnot(state, c, t):
    s = state.movedim((c + 1, t + 1), (1, 2))
    s = torch.stack([s[:, 0], s[:, 1].flip(1)], dim=1)
    return s.movedim((1, 2), (c + 1, t + 1))

def _ry(theta):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)

def _rz(theta):
    e = torch.exp(-0.5j * theta.to(torch.complex64)); z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)

def circuit(inputs, weights):
    """RY angle encoding, DEPTH x (RY, RZ per qubit + CNOT ring i->i+1), returns <Z_i>, shape (B, N_QUBITS).
    Same gate sequence as the PennyLane qnode of the original notebook."""
    B = inputs.shape[0]
    state = torch.zeros((B,) + (2,) * N_QUBITS, dtype=torch.complex64, device=inputs.device)
    state[(slice(None),) + (0,) * N_QUBITS] = 1.0
    for i in range(N_QUBITS): state = _apply_1q(state, _ry(inputs[:, i]), i)
    for l in range(DEPTH):
        for i in range(N_QUBITS):
            state = _apply_1q(state, _ry(weights[l, i, 0]), i)
            state = _apply_1q(state, _rz(weights[l, i, 1]), i)
        for i in range(N_QUBITS): state = _cnot(state, i, (i + 1) % N_QUBITS)
    p = state.abs() ** 2
    return torch.stack([p.select(i + 1, 0).flatten(1).sum(1) - p.select(i + 1, 1).flatten(1).sum(1) for i in range(N_QUBITS)], 1)

# %% ------------------------------------------------------------------ check against PennyLane (skipped if not installed)
def check_pennylane():
    try:
        import pennylane as qml
    except ImportError:
        try:
            os.system(f"{sys.executable} -m pip install -q pennylane"); import pennylane as qml
        except Exception as e:
            print("PennyLane check skipped:", e); return None
    dev = qml.device("default.qubit", wires=N_QUBITS)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def qn(x, w):
        for i in range(N_QUBITS): qml.RY(x[i], wires=i)
        for l in range(DEPTH):
            for i in range(N_QUBITS): qml.RY(w[l, i, 0], wires=i); qml.RZ(w[l, i, 1], wires=i)
            for i in range(N_QUBITS): qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
    g = torch.Generator().manual_seed(1)
    x = (torch.rand(8, N_QUBITS, generator=g) * 2 - 1) * math.pi
    w = torch.randn(DEPTH, N_QUBITS, 2, generator=g, dtype=torch.float64)
    ref = torch.stack([torch.stack(qn(x[b].double(), w)) for b in range(8)]).float()
    ours = circuit(x, w.float())
    err = (ref - ours).abs().max().item()
    print(f"PennyLane vs state-vector simulator: max |difference| = {err:.2e}")
    assert err < 1e-4
    return err
PL_ERR = None if SMOKE else check_pennylane()

# %% ------------------------------------------------------------------ models
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                                 nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU())
        self.mu, self.lv = nn.Linear(256 * 64, LATENT_DIM), nn.Linear(256 * 64, LATENT_DIM)
        self.fc = nn.Linear(LATENT_DIM, 256 * 64)
        self.dec = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh())
    def encode(self, x): h = self.enc(x).flatten(1); return self.mu(h), self.lv(h)
    def decode(self, z): return self.dec(self.fc(z).view(-1, 256, 8, 8))
    def forward(self, x):
        mu, lv = self.encode(x); z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.decode(z), mu, lv

class QuantumGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_weights = nn.Parameter(torch.randn(DEPTH, N_QUBITS, 2) * 0.1)
        self.label_emb = nn.Embedding(NC, N_QUBITS)
        self.head = nn.Sequential(nn.Linear(2 * N_QUBITS, 64), nn.ReLU(), nn.Linear(64, LATENT_DIM))
    def forward(self, noise, y):
        e = self.label_emb(y)
        m = circuit((noise + e).clamp(-math.pi, math.pi), self.q_weights)
        return self.head(torch.cat([m, e], 1))

class ClassicalGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(NC, N_QUBITS)
        self.head = nn.Sequential(nn.Linear(2 * N_QUBITS, 64), nn.ReLU(), nn.Linear(64, LATENT_DIM))
    def forward(self, noise, y): return self.head(torch.cat([noise, self.label_emb(y)], 1))

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(NC, 8)
        self.net = nn.Sequential(nn.Linear(LATENT_DIM + 8, 128), nn.LayerNorm(128), nn.LeakyReLU(0.2),
                                 nn.Linear(128, 64), nn.LayerNorm(64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
    def forward(self, z, y): return self.net(torch.cat([z, self.emb(y)], 1))

def n_params(m): return sum(p.numel() for p in m.parameters())

def classifier():
    if HAVE_TV and not SMOKE:
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); m.fc = nn.Linear(m.fc.in_features, NC)
    else:                                                # smoke test: tiny CNN, no download
        m = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, NC))
    return m.to(device)

# %% ------------------------------------------------------------------ training stages
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def load_tensors(df, tf):
    """All images of df through tf, stacked once (the VAE stage reads each image thousands of times)."""
    X, Y = [], []
    for x, y in loader(ImgDS(df, tf), False, 128): X.append(x); Y.append(y)
    return torch.cat(X), torch.cat(Y)

def train_vae(df):
    """v2: fixed budget of VAE_STEPS steps (batch 64, random horizontal flips, cosine lr 1e-3 -> 1e-5)."""
    X, Yall = load_tensors(df, tf_vae); X = X.to(device)
    vae = VAE().to(device); opt = torch.optim.AdamW(vae.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=VAE_STEPS, eta_min=1e-5); vae.train()
    report = max(1, VAE_STEPS // 6); tot, n = 0.0, 0
    for step in range(1, VAE_STEPS + 1):
        idx = torch.randint(0, len(X), (64,), device=device); x = X[idx]
        flip = torch.rand(len(x), device=device) < 0.5; x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        r, mu, lv = vae(x)
        loss = F.mse_loss(r, x, reduction="sum") / x.size(0) + BETA_VAE * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item(); n += 1
        if step % report == 0 or step == VAE_STEPS: print(f"    VAE step {step}: loss {tot / n:.1f}"); tot, n = 0.0, 0
    vae.eval()
    with torch.no_grad(): Z = torch.cat([vae.encode(X[i:i + 256])[0] for i in range(0, len(X), 256)]).cpu()
    return vae, Z, Yall

def train_wgan(gen, Z, Y):
    """v2: fixed budget of GAN_STEPS generator steps; Z is the standardised latent (mean 0, SD 1 per dimension)."""
    critic = Critic().to(device)
    go = torch.optim.Adam(gen.parameters(), lr=1e-4, betas=(0.5, 0.9)); co = torch.optim.Adam(critic.parameters(), lr=1e-4, betas=(0.5, 0.9))
    Zd, Yd = Z.to(device), Y.to(device); report = max(1, GAN_STEPS // 5); dl_, gl_ = [], []
    for step in range(1, GAN_STEPS + 1):
            idx = torch.randint(0, len(Zd), (64,), device=device)
            z, y = Zd[idx], Yd[idx]; B = z.size(0)
            for _ in range(N_CRITIC):
                fz = gen(torch.randn(B, N_QUBITS, device=device), y).detach()
                eps = torch.rand(B, 1, device=device); zh = (eps * z + (1 - eps) * fz).requires_grad_(True)
                gr = torch.autograd.grad(critic(zh, y).sum(), zh, create_graph=True)[0]
                ld = critic(fz, y).mean() - critic(z, y).mean() + 10 * ((gr.norm(2, dim=1) - 1) ** 2).mean()
                co.zero_grad(); ld.backward(); co.step()
            lg = -critic(gen(torch.randn(B, N_QUBITS, device=device), y), y).mean()
            go.zero_grad(); lg.backward(); go.step(); dl_.append(ld.item()); gl_.append(lg.item())
            if step % report == 0 or step == GAN_STEPS:
                print(f"    GAN step {step}: D {np.mean(dl_):.3f}  G {np.mean(gl_):.3f}"); dl_, gl_ = [], []
    gen.eval(); return gen

@torch.no_grad()
def synthesise(gen, vae, zm, zs):
    """Generator works in standardised latent space; returns images, labels and standardised latents."""
    y = torch.arange(NC, device=device).repeat_interleave(N_SYNTH)
    z = gen(torch.randn(len(y), N_QUBITS, device=device), y)
    return vae.decode(z * zs.to(device) + zm.to(device)).cpu(), y.cpu(), z.cpu()

@torch.no_grad()
def reconstruct(vae, X):
    """Decode the encoder mean of each image (no sampling)."""
    return torch.cat([vae.decode(vae.encode(X[i:i + 256].to(device))[0]).cpu() for i in range(0, len(X), 256)])

def diversity(imgs, seed, n_pairs=200):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(imgs), generator=g)[: 2 * n_pairs].view(-1, 2)
    ss = []
    for a, b in idx:
        x, y = imgs[a].flatten().double(), imgs[b].flatten().double()
        mx, my, sx, sy = x.mean(), y.mean(), x.std(unbiased=False), y.std(unbiased=False)
        sxy = ((x - mx) * (y - my)).mean(); c1, c2 = 0.01 ** 2, 0.03 ** 2
        ss.append(((2 * mx * my + c1) * (2 * sxy + c2) / ((mx ** 2 + my ** 2 + c1) * (sx ** 2 + sy ** 2 + c2))).item())
    return imgs.std(dim=0).mean().item(), float(np.mean(ss))

@torch.no_grad()
def predict(model, dl):
    model.eval(); P, Yt = [], []
    for x, y in dl: P.append(torch.softmax(model(x.to(device)), 1).cpu()); Yt.append(y)
    return torch.cat(P).numpy(), torch.cat(Yt).numpy()

def train_classifier(train_ds, seed):
    seed_all(seed); model = classifier()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4); ce = nn.CrossEntropyLoss()
    dl = loader(train_ds, True); val_dl = loader(ImgDS(val_df, tf_eval), False, 64)
    total = max(CLF_EPOCHS * len(dl), CLF_MIN_STEPS); evals = 5; every = math.ceil(total / evals)
    best, best_state, step = -1, None, 0
    while step < total:
        model.train()
        for x, y in dl:
            loss = ce(model(x.to(device)), y.to(device)); opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % every == 0 or step == total:
                p, yt = predict(model, val_dl); acc = accuracy_score(yt, p.argmax(1))
                if acc > best: best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.train()
            if step >= total: break
    model.load_state_dict(best_state); return model, best, total

def metrics(p, yt):
    pred = p.argmax(1)
    try: auc = roc_auc_score(yt, p, multi_class="ovr", average="macro")
    except ValueError: auc = float("nan")
    conf, hit = p.max(1), (pred == yt)
    bins = np.linspace(0, 1, 11); ece = sum(abs(hit[(conf > lo) & (conf <= hi)].mean() - conf[(conf > lo) & (conf <= hi)].mean()) * ((conf > lo) & (conf <= hi)).mean()
              for lo, hi in zip(bins[:-1], bins[1:]) if ((conf > lo) & (conf <= hi)).any())
    out = {"acc": accuracy_score(yt, pred), "macro_f1": f1_score(yt, pred, average="macro"), "macro_auc": auc, "ece": float(ece)}
    for i, l in enumerate(LABELS): out[f"f1_{l}"] = f1_score(yt == i, pred == i)
    return out

# %% ------------------------------------------------------------------ main loop (resumable)
RES = os.path.join(OUT, "runs.csv"); GEN = os.path.join(OUT, "generators.csv")
done = set(map(tuple, pd.read_csv(RES)[["seed", "fraction"]].drop_duplicates().values.tolist())) if os.path.exists(RES) else set()
test_dl = loader(ImgDS(test_df, tf_eval), False, 64)
X_test_vae, Y_test_vae = load_tensors(test_df, tf_vae)          # v2: for reconstruction fidelity
meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "device": str(device), "torch": torch.__version__, "seeds": SEEDS, "fractions": FRACTIONS,
        "n_train_pool": len(train_pool), "n_val": len(val_df), "n_test": len(test_df), "pennylane_check_max_abs_diff": PL_ERR, "smoke": SMOKE, "version": "v2",
        "latent_dim": LATENT_DIM, "vae_steps": VAE_STEPS, "gan_steps": GAN_STEPS, "n_critic": N_CRITIC, "n_synth": N_SYNTH}
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)

for frac in FRACTIONS:
    for seed in SEEDS:
        if (seed, frac) in done: print("skip", seed, frac); continue
        t0 = time.time(); print(f"\n=== fraction {frac:.2f} | seed {seed} ===")
        lab = labelled_subset(frac, seed); bal = balance(lab, seed)
        seed_all(seed); tv = time.time(); vae, Z, Y = train_vae(bal); vae_sec = time.time() - tv
        zm, zsd = Z.mean(0), Z.std(0).clamp_min(1e-6); Zs = (Z - zm) / zsd        # v2: standardised latents
        recon = reconstruct(vae, X_test_vae); recon_mse = F.mse_loss(recon, X_test_vae).item()
        gens = {}
        for name, G in [("+Quantum", QuantumGenerator), ("+Classical", ClassicalGenerator)]:
            seed_all(seed); print("  training", name); tg = time.time()
            gens[name] = (train_wgan(G().to(device), Zs, Y), time.time() - tg)
        rows, grows = [], []
        real_ds = ImgDS(bal, tf_train); synth = {}
        for name, (g, gt) in gens.items():
            seed_all(seed + 100); imgs, ys, zs = synthesise(g, vae, zm, zsd); synth[name] = (imgs, ys)
            pstd, ssim = diversity(imgs, seed)
            d_nn = torch.cdist(zs, Zs).min(1).values.mean().item()                     # in standardised units
            grows.append({"seed": seed, "fraction": frac, "generator": name, "params": n_params(g), "gan_seconds": round(gt, 1),
                          "pixel_std": pstd, "global_ssim": ssim, "latent_nn_dist": d_nn,
                          "vae_seconds": round(vae_sec, 1), "recon_mse_test": recon_mse})
        for cond in CONDITIONS:
            ds = real_ds if cond == "Real-only" else ConcatDataset([real_ds, SynthDS(*synth[cond])])
            tc = time.time(); model, val_acc, steps = train_classifier(ds, seed)
            p, yt = predict(model, test_dl); m = metrics(p, yt)
            np.savez_compressed(os.path.join(OUT, f"pred_s{seed}_f{frac:.2f}_{cond.strip('+')}.npz"), p=p.astype(np.float32), y=yt)
            rows.append({"seed": seed, "fraction": frac, "condition": cond, "n_labelled": len(lab), "n_real_balanced": len(bal),
                         "n_synth": 0 if cond == "Real-only" else len(synth[cond][1]), "steps": steps, "val_acc": val_acc,
                         **{f"test_{k}": v for k, v in m.items()}, "clf_seconds": round(time.time() - tc, 1)})
            print(f"  {cond:11s} val {val_acc:.4f} | test acc {m['acc']:.4f} macro-F1 {m['macro_f1']:.4f} AUC {m['macro_auc']:.4f}")
            if cond == "Real-only":                       # class fidelity of synthetic images under the real-only model
                for gname, (imgs, ys) in synth.items():
                    ps, _ = predict(model, loader(SynthDS(imgs, ys), False, 64))
                    next(r for r in grows if r["generator"] == gname)["class_fidelity"] = float((ps.argmax(1) == ys.numpy()).mean())
                pr, _ = predict(model, loader(SynthDS(recon, Y_test_vae), False, 64))          # v2: ceiling for fidelity
                recon_fid = float((pr.argmax(1) == Y_test_vae.numpy()).mean())
                for r in grows: r["recon_fidelity_test"] = recon_fid
                print(f"  VAE reconstructions of test images: MSE {recon_mse:.4f} | Real-only accuracy on them {recon_fid:.4f}")
                for r in grows: print(f"  {r['generator']:11s} class fidelity {r['class_fidelity']:.3f} | pixel SD {r['pixel_std']:.3f}")
                if seed == SEEDS[0] and frac == 1.0: torch.save(model.state_dict(), os.path.join(OUT, "realonly_s0_f1.pt"))
            if seed == SEEDS[0] and frac == 1.0 and cond != "Real-only": torch.save(model.state_dict(), os.path.join(OUT, f"{cond.strip('+')}_s0_f1.pt"))
        if seed == SEEDS[0]:
            pick = torch.cat([torch.arange(N_EXAMPLES) + c * N_SYNTH for c in range(NC)])   # v2: every class, cloned
            ex = {k: v[0][pick].clone() for k, v in synth.items()}
            ti = torch.cat([torch.nonzero(Y_test_vae == c).flatten()[:N_EXAMPLES] for c in range(NC)])
            ex.update({"labels": torch.arange(NC).repeat_interleave(N_EXAMPLES), "test_real": X_test_vae[ti].clone(),
                       "test_recon": recon[ti].clone(), "test_labels": Y_test_vae[ti].clone(), "class_names": LABELS})
            torch.save(ex, os.path.join(OUT, f"synth_examples_f{frac:.2f}.pt"))
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False)
        pd.DataFrame(grows).to_csv(GEN, mode="a", header=not os.path.exists(GEN), index=False)
        print(f"  unit done in {(time.time() - t0) / 60:.1f} min")

# %% ------------------------------------------------------------------ summary and paired tests
from scipy.stats import ttest_rel, wilcoxon, t as tdist
R = pd.read_csv(RES); Gd = pd.read_csv(GEN)
summ = R.groupby(["fraction", "condition"])[["test_acc", "test_macro_f1", "test_macro_auc", "test_ece"]].agg(["mean", "std"]).round(4)
print(summ.to_string()); summ.to_csv(os.path.join(OUT, "summary.csv"))
tests = []
for frac in sorted(R.fraction.unique()):
    piv = R[R.fraction == frac].pivot(index="seed", columns="condition", values="test_acc")
    for a, b in [("+Quantum", "Real-only"), ("+Classical", "Real-only"), ("+Quantum", "+Classical")]:
        if a not in piv or b not in piv or len(piv) < 2: continue
        d = (piv[a] - piv[b]).values; n = len(d); se = d.std(ddof=1) / np.sqrt(n)
        tests.append({"fraction": frac, "comparison": f"{a} vs {b}", "n_seeds": n, "mean_diff": d.mean(),
                      "ci95_low": d.mean() - tdist.ppf(0.975, n - 1) * se, "ci95_high": d.mean() + tdist.ppf(0.975, n - 1) * se,
                      "paired_t_p": ttest_rel(piv[a], piv[b]).pvalue,
                      "wilcoxon_p": wilcoxon(piv[a], piv[b]).pvalue if n >= 5 and np.any(d != 0) else np.nan})
TT = pd.DataFrame(tests)
if len(TT):
    TT = TT.sort_values("paired_t_p").reset_index(drop=True); m = len(TT)   # Holm over all comparisons
    TT["holm_p"] = np.minimum(1, np.maximum.accumulate([(m - i) * p for i, p in enumerate(TT.paired_t_p)]))
    TT = TT.sort_values(["fraction", "comparison"]); print(TT.round(4).to_string()); TT.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False)
print(Gd.groupby(["fraction", "generator"])[["pixel_std", "global_ssim", "latent_nn_dist", "class_fidelity", "recon_fidelity_test", "recon_mse_test"]].agg(["mean", "std"]).round(4).to_string())
json.dump({**meta, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)

# %% ------------------------------------------------------------------ Grad-CAM (seed 0, full data, 2 test images per class)
if not SMOKE and HAVE_TV:
    import matplotlib; import matplotlib.pyplot as plt
    pick = pd.concat([test_df[test_df["label"] == l].sample(2, random_state=0) for l in LABELS]).reset_index(drop=True)
    fig, ax = plt.subplots(3, len(pick), figsize=(2.2 * len(pick), 7))
    for r, cond in enumerate(CONDITIONS):
        mdl = classifier(); mdl.load_state_dict(torch.load(os.path.join(OUT, f"{cond.strip('+').replace('Real-only', 'realonly')}_s0_f1.pt"), map_location=device)); mdl.eval()
        acts = {}
        h1 = mdl.layer4[-1].register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
        for c in range(len(pick)):
            x, y = ImgDS(pick, tf_eval)[c]; x = x[None].to(device)
            out = mdl(x); k = out.argmax(1).item(); g = torch.autograd.grad(out[0, k], acts["a"])[0]
            cam = F.relu((g.mean((2, 3), keepdim=True) * acts["a"]).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(IMG, IMG), mode="bilinear")[0, 0].detach().cpu().numpy(); cam = (cam - cam.min()) / (cam.max() + 1e-8)
            base = (x[0].cpu() * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).permute(1, 2, 0).clamp(0, 1).numpy()
            ax[r, c].imshow(base); ax[r, c].imshow(cam, cmap="jet", alpha=0.4); ax[r, c].axis("off")
            ax[r, c].set_title(f"{LABELS[y]}\n→{LABELS[k]}", fontsize=7)
        h1.remove(); ax[r, 0].text(-20, IMG / 2, cond, rotation=90, va="center", ha="right", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "gradcam.png"), dpi=200)
print("done; download the folder", OUT)
