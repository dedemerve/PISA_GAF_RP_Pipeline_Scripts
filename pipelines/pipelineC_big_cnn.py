import numpy as np, json
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score, accuracy_score

torch.manual_seed(42)
OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

tt_big = np.load(f"{OUT}/tt_big.npy")
y_big = np.load(f"{OUT}/y_big.npy")
gaf_pad_flat = np.load(f"{OUT}/gaf_feats_big.npy")
gaf_pad_img = gaf_pad_flat.reshape(-1, 1, 40, 40).astype(np.float32)
N = len(y_big)
print(f"N={N}, RapidGuesser={y_big.sum()} ({y_big.mean()*100:.1f}%)", flush=True)

class CNN_A(nn.Module):
    """Original: 3 conv layers, 16-32-32 filters."""
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32*4*4, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))
    def forward(self, x): return self.fc(self.conv(x))

class CNN_B(nn.Module):
    """Shallower, wider: 2 conv layers, 32-64 filters."""
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64*4*4, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))
    def forward(self, x): return self.fc(self.conv(x))

class CNN_C(nn.Module):
    """Deeper, with batchnorm: 4 conv layers, 16-32-64-64 filters."""
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64*2*2, 32), nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, 2))
    def forward(self, x): return self.fc(self.conv(x))

def train_eval_cnn(model_cls, X_img, y, name, epochs=20, lr=1e-3, n_splits=5, oof_store=None):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, kappas, aucs = [], [], []
    oof = np.zeros(len(y)) if oof_store is not None else None
    for tr, te in skf.split(X_img, y):
        Xtr, Xte = X_img[tr], X_img[te]
        ytr = y[tr]
        mu, sd = Xtr.mean(), Xtr.std() + 1e-6
        Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd

        model = model_cls()
        cc = np.bincount(ytr, minlength=2)
        w = torch.tensor([1.0/max(cc[0],1), 1.0/max(cc[1],1)], dtype=torch.float32); w = w/w.sum()*2
        crit = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr, dtype=torch.long); Xte_t = torch.tensor(Xte)
        model.train()
        n = Xtr_t.shape[0]; bs = 128
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i:i+bs]
                opt.zero_grad()
                loss = crit(model(Xtr_t[idx]), ytr_t[idx])
                loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            proba = torch.softmax(model(Xte_t), dim=1)[:,1].numpy()
        pred = (proba >= 0.5).astype(int)
        if oof is not None: oof[te] = proba
        accs.append(accuracy_score(y[te], pred))
        kappas.append(cohen_kappa_score(y[te], pred))
        try: aucs.append(roc_auc_score(y[te], proba))
        except ValueError: aucs.append(np.nan)
    k, a = np.mean(kappas), np.nanmean(aucs)
    print(f"[{name}] kappa={k:.4f}±{np.std(kappas):.4f}, AUC={a:.3f}±{np.nanstd(aucs):.3f}", flush=True)
    if oof is not None: oof_store['oof'] = oof
    return k, a

print("\n=== LAYER 3: CNN, 3 architecture variants, GAF padded (best repr), N=%d ===" % N, flush=True)
oof_A = {}
kA, aA = train_eval_cnn(CNN_A, gaf_pad_img, y_big, "CNN-A (3conv,16-32-32, original)", oof_store=oof_A)
oof_B = {}
kB, aB = train_eval_cnn(CNN_B, gaf_pad_img, y_big, "CNN-B (2conv,32-64, wider/shallower)", oof_store=oof_B)
oof_C = {}
kC, aC = train_eval_cnn(CNN_C, gaf_pad_img, y_big, "CNN-C (4conv,16-32-64-64,batchnorm, deeper)", oof_store=oof_C)

THRESH = 0.6
print("\n=== FALSIFICATION TEST, N=8000, THREE CNN ARCHITECTURES (threshold=0.6) ===", flush=True)
for name, (k, a) in [("CNN-A", (kA,aA)), ("CNN-B", (kB,aB)), ("CNN-C", (kC,aC))]:
    v = "PASS" if k >= THRESH else "FAIL (falsifiye)"
    print(f"{name}: kappa={k:.4f}, AUC={a:.3f} -> {v}", flush=True)

best_oof = oof_A['oof'] if aA >= max(aB, aC) else (oof_B['oof'] if aB >= aC else oof_C['oof'])
best_name = "CNN-A" if aA >= max(aB, aC) else ("CNN-B" if aB >= aC else "CNN-C")
np.save(f"{OUT}/oof_best_cnn_big.npy", best_oof)
with open(f"{OUT}/bigN_cnn_results.json", "w") as f:
    json.dump({"CNN-A": [kA,aA], "CNN-B": [kB,aB], "CNN-C": [kC,aC], "best": best_name}, f, indent=2)
print(f"\nBest architecture by AUC: {best_name}", flush=True)
print("DONE pipelineC", flush=True)
