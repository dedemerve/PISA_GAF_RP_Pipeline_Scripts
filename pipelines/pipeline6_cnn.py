import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

tt_sample = np.load(f"{OUT}/tt_sample.npy")
item_thr = np.load(f"{OUT}/item_thresholds_ntratio.npy")

def rapid_guesser_labels(tt_matrix, item_thr, rgr_cutoff=0.10):
    valid = ~np.isnan(tt_matrix)
    rapid = valid & (tt_matrix < item_thr[None, :])
    n_valid = valid.sum(axis=1)
    n_rapid = rapid.sum(axis=1)
    rgr = np.where(n_valid > 0, n_rapid / np.maximum(n_valid, 1), np.nan)
    lab = (rgr > rgr_cutoff).astype(float)
    lab[n_valid == 0] = np.nan
    return lab

y = rapid_guesser_labels(tt_sample, item_thr).astype(int)
print("N=%d, RapidGuesser=%d, Normal=%d" % (len(y), y.sum(), (y==0).sum()), flush=True)

# reshape flattened feats back to 2D images: padded = 40x40, no-pad = 64x64
def load_img(name, size):
    flat = np.load(f"{OUT}/{name}.npy")
    return flat.reshape(-1, 1, size, size).astype(np.float32)

gaf_pad_img = load_img("gaf_feats", 40)
rp_pad_img = load_img("rp_feats", 40)
gafrp_pad_img = np.concatenate([gaf_pad_img, rp_pad_img], axis=1)  # 2-channel

gaf_np_img = load_img("gaf_feats_nopad", 64)
rp_np_img = load_img("rp_feats_nopad", 64)
gafrp_np_img = np.concatenate([gaf_np_img, rp_np_img], axis=1)

class SimpleCNN(nn.Module):
    def __init__(self, in_ch, img_size):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(32*4*4, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2)
        )
    def forward(self, x):
        return self.fc(self.conv(x))

def train_eval_cnn(X_img, y, name, epochs=25, lr=1e-3, n_splits=5):
    device = "cpu"
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, kappas, aucs = [], [], []
    for fold, (tr, te) in enumerate(skf.split(X_img, y)):
        Xtr, Xte = X_img[tr], X_img[te]
        ytr, yte = y[tr], y[te]
        mu, sd = Xtr.mean(), Xtr.std() + 1e-6
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd

        model = SimpleCNN(X_img.shape[1], X_img.shape[2]).to(device)
        class_counts = np.bincount(ytr, minlength=2)
        w = torch.tensor([1.0/max(class_counts[0],1), 1.0/max(class_counts[1],1)], dtype=torch.float32)
        w = w / w.sum() * 2
        crit = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr, dtype=torch.long)
        Xte_t = torch.tensor(Xte); yte_t = torch.tensor(yte, dtype=torch.long)

        model.train()
        n = Xtr_t.shape[0]
        bs = 64
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i:i+bs]
                opt.zero_grad()
                out = model(Xtr_t[idx])
                loss = crit(out, ytr_t[idx])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(Xte_t)
            proba = torch.softmax(logits, dim=1)[:, 1].numpy()
            pred = (proba >= 0.5).astype(int)

        accs.append(accuracy_score(yte, pred))
        kappas.append(cohen_kappa_score(yte, pred))
        try:
            aucs.append(roc_auc_score(yte, proba))
        except ValueError:
            aucs.append(np.nan)

    print(f"[{name}] CNN 5-fold CV held-out: acc={np.mean(accs):.3f}±{np.std(accs):.3f}, "
          f"kappa={np.mean(kappas):.4f}±{np.std(kappas):.4f}, AUC={np.nanmean(aucs):.3f}±{np.nanstd(aucs):.3f}",
          flush=True)
    return np.mean(kappas), np.nanmean(aucs)

print("\n=== CNN SUPERVISED TEST (2-3 conv layers, same 5-fold CV, held-out) ===", flush=True)
results = {}
results["GAF padded CNN"] = train_eval_cnn(gaf_pad_img, y, "GAF padded CNN")
results["RP padded CNN"] = train_eval_cnn(rp_pad_img, y, "RP padded CNN")
results["GAF+RP padded CNN (2ch)"] = train_eval_cnn(gafrp_pad_img, y, "GAF+RP padded CNN")
results["GAF no-pad CNN"] = train_eval_cnn(gaf_np_img, y, "GAF no-pad CNN")
results["RP no-pad CNN"] = train_eval_cnn(rp_np_img, y, "RP no-pad CNN")
results["GAF+RP no-pad CNN (2ch)"] = train_eval_cnn(gafrp_np_img, y, "GAF+RP no-pad CNN")

THRESH = 0.6
print("\n=== FALSIFICATION TEST — CNN, HELD-OUT (kappa threshold = 0.6) ===", flush=True)
for name, (k, auc) in results.items():
    verdict = "PASS" if k >= THRESH else "FAIL (falsifiye)"
    print(f"{name}: kappa={k:.4f}, AUC={auc:.3f} -> {verdict}", flush=True)

import json
with open(f"{OUT}/cnn_results.json", "w") as f:
    json.dump({k: {"kappa": v[0], "auc": v[1]} for k, v in results.items()}, f, indent=2)
print("DONE", flush=True)
