"""Re-check class fidelity locally: load the saved seed-0 synthetic images (full storage behind the saved
16-image slices) and the saved Real-only ResNet-18 (seed 0, 100 % labels), and classify the images."""
import sys, json, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
R = sys.argv[1]; OUT = sys.argv[2]
LABELS = ["glioma", "meningioma", "no_tumor", "pituitary"]
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]

class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.conv1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.bn1 = nn.BatchNorm2d(o)
        s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.bn2 = nn.BatchNorm2d(o)
        s.downsample = nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o)) if (st != 1 or i != o) else None
    def forward(s, x):
        r = x if s.downsample is None else s.downsample(x)
        return F.relu(s.bn2(s.conv2(F.relu(s.bn1(s.conv1(x))))) + r)
class ResNet18(nn.Module):
    def __init__(s, nc=4):
        super().__init__()
        s.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); s.bn1 = nn.BatchNorm2d(64); s.maxpool = nn.MaxPool2d(3, 2, 1)
        s.layer1 = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1)); s.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128, 1))
        s.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256, 1)); s.layer4 = nn.Sequential(Block(256, 512, 2), Block(512, 512, 1))
        s.fc = nn.Linear(512, nc)
    def forward(s, x):
        x = s.maxpool(F.relu(s.bn1(s.conv1(x))))
        x = s.layer4(s.layer3(s.layer2(s.layer1(x))))
        return s.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))

def full(t):          # recover the whole tensor behind a saved slice
    st = t.untyped_storage(); n = st.nbytes() // t.element_size()
    return torch.tensor([], dtype=t.dtype).set_(st, 0, (n // (128 * 128), 1, 128, 128))

def prep(imgs):       # identical to SynthDS in qlgan_rerun.py
    x = (imgs * 0.5 + 0.5).clamp(0, 1).repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD

m = ResNet18(); print(m.load_state_dict(torch.load(f"{R}/realonly_s0_f1.pt", map_location="cpu"))); m.eval()
torch.set_num_threads(8)
res = {}
for frac in ["0.05", "0.10", "0.25", "1.00"]:
    ex = torch.load(f"{R}/synth_examples_f{frac}.pt", map_location="cpu")
    for g, t in ex.items():
        imgs = full(t); n = len(imgs); y = torch.arange(4).repeat_interleave(n // 4)
        with torch.no_grad():
            p = torch.cat([torch.softmax(m(prep(imgs[i:i + 100])), 1) for i in range(0, n, 100)])
        pred = p.argmax(1)
        res[f"{frac} {g}"] = {"n": n, "fidelity": float((pred == y).float().mean()),
                              "pred_counts": {LABELS[k]: int((pred == k).sum()) for k in range(4)},
                              "pix_std_per_class": [float(imgs[y == k].std(0).mean()) for k in range(4)],
                              "between_class_mean_diff": float((imgs[y == 0].mean(0) - imgs[y == 3].mean(0)).abs().mean())}
        print(frac, g, json.dumps(res[f"{frac} {g}"]))
        np.save(f"{OUT}/synth_{frac}_{g.strip('+')}.npy", imgs[:: max(1, n // 4 // 6)][:24].numpy()) if False else None
        if frac == "1.00":
            torch.save({"imgs": imgs, "y": y}, f"{OUT}/synth_full_f1.00_{g.strip('+')}.pt")
json.dump(res, open(f"{OUT}/fidelity_check.json", "w"), indent=1)
