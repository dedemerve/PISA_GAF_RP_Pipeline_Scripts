import numpy as np, json
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score, accuracy_score

torch.manual_seed(42)
OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

gaf_pad_flat = np.load(f"{OUT}/gaf_feats_big.npy")
gaf_pad_img = gaf_pad_flat.reshape(-1, 1, 40, 40).astype(np.float32)
y_big = np.load(f"{OUT}/y_big.npy")
N = len(y_big)

class CNN_A(nn.Module):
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
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64*4*4, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))
    def forward(self, x): return self.fc(self.conv(x))

def train_eval_cnn(model_cls, X_img, y, name, epochs=20, lr=1e-3, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    kappas, aucs = [], []
    oof = np.zeros(len(y))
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
        oof[te] = proba
        kappas.append(cohen_kappa_score(y[te], pred))
        try: aucs.append(roc_auc_score(y[te], proba))
        except ValueError: aucs.append(np.nan)
    pooled_auc = roc_auc_score(y, oof)
    print(f"[{name}] per-fold-mean kappa={np.mean(kappas):.4f}, per-fold-mean AUC={np.nanmean(aucs):.4f}, POOLED OOF AUC={pooled_auc:.4f}", flush=True)
    return oof, np.mean(kappas), pooled_auc

oof_A, kA, aA_pooled = train_eval_cnn(CNN_A, gaf_pad_img, y_big, "CNN-A")
np.save(f"{OUT}/oof_cnnA_big.npy", oof_A)
oof_B, kB, aB_pooled = train_eval_cnn(CNN_B, gaf_pad_img, y_big, "CNN-B")
np.save(f"{OUT}/oof_cnnB_big.npy", oof_B)

with open(f"{OUT}/bigN_cnn_pooled_auc.json", "w") as f:
    json.dump({"CNN-A_pooled_auc": aA_pooled, "CNN-A_kappa": kA, "CNN-B_pooled_auc": aB_pooled, "CNN-B_kappa": kB}, f, indent=2)
print("DONE pipelineE", flush=True)
