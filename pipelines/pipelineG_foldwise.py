import numpy as np, json
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, roc_auc_score, accuracy_score

torch.manual_seed(42)
np.random.seed(42)
OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

tt_big = np.load(f"{OUT}/tt_big.npy")
y_big = np.load(f"{OUT}/y_big.npy")
N = len(y_big)
print(f"N={N}, RapidGuesser={y_big.sum()} ({y_big.mean()*100:.1f}%)", flush=True)

def gaf(x):
    mn, mx = x.min(), x.max()
    xs = np.zeros_like(x) if mx - mn < 1e-9 else (2*(x-mn)/(mx-mn) - 1)
    xs = np.clip(xs.astype(np.float64), -1, 1)
    phi = np.arccos(xs)
    return np.cos(phi[:, None] + phi[None, :])

def rp(x, eps_frac=0.1):
    d = np.abs(x[:, None] - x[None, :])
    eps = eps_frac * (d.max() - d.min() + 1e-9)
    return (d <= eps).astype(np.float32)

def downsample(img, size):
    n = img.shape[0]
    idx = np.linspace(0, n, size + 1).astype(int)
    out = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            block = img[idx[i]:idx[i+1], idx[j]:idx[j+1]]
            out[i, j] = block.mean() if block.size else 0.0
    return out

def make_padded_images(tt_subset, item_mean, item_std):
    """Standardize using TRAINING-FOLD item_mean/item_std (fold-wise, leakage-free)."""
    z = (tt_subset - item_mean) / item_std
    mask = np.isnan(z)
    z_filled = np.clip(np.where(mask, 0.0, z), -4, 4)
    n = z_filled.shape[0]
    gaf_feats = np.zeros((n, 40*40), dtype=np.float32)
    rp_feats = np.zeros((n, 40*40), dtype=np.float32)
    for i in range(n):
        gaf_feats[i] = downsample(gaf(z_filled[i]), 40).ravel()
        rp_feats[i] = downsample(rp(z_filled[i]), 40).ravel()
    return gaf_feats, rp_feats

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

class CNN_C(nn.Module):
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

def train_cnn_fold(model_cls, Xtr_img, ytr, Xte_img, epochs=20, lr=1e-3, bs=128):
    mu, sd = Xtr_img.mean(), Xtr_img.std() + 1e-6
    Xtr_img = (Xtr_img - mu) / sd; Xte_img = (Xte_img - mu) / sd
    model = model_cls()
    cc = np.bincount(ytr, minlength=2)
    w = torch.tensor([1.0/max(cc[0],1), 1.0/max(cc[1],1)], dtype=torch.float32); w = w/w.sum()*2
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t = torch.tensor(Xtr_img); ytr_t = torch.tensor(ytr, dtype=torch.long); Xte_t = torch.tensor(Xte_img)
    model.train()
    n = Xtr_t.shape[0]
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
    return proba

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(tt_big, y_big))

oof_lr_gaf = np.zeros(N); oof_lr_rp = np.zeros(N); oof_lr_gafrp = np.zeros(N)
oof_cnnA = np.zeros(N); oof_cnnB = np.zeros(N); oof_cnnC = np.zeros(N)
kappas_lr_gaf, kappas_lr_rp, kappas_lr_gafrp = [], [], []
kappas_cnnA, kappas_cnnB, kappas_cnnC = [], [], []

for fi, (tr, te) in enumerate(folds):
    print(f"\n--- Fold {fi+1}/5 ---", flush=True)
    item_mean = np.nanmean(tt_big[tr], axis=0)
    item_std = np.nanstd(tt_big[tr], axis=0)
    item_std[item_std == 0] = 1.0

    gaf_tr, rp_tr = make_padded_images(tt_big[tr], item_mean, item_std)
    gaf_te, rp_te = make_padded_images(tt_big[te], item_mean, item_std)
    print(f"  fold-wise standardized images generated (train={len(tr)}, test={len(te)})", flush=True)

    ytr, yte = y_big[tr], y_big[te]

    # Logistic regression (GAF, RP, GAF+RP)
    for name, Xtr, Xte, store_oof, store_k in [
        ("GAF", gaf_tr, gaf_te, oof_lr_gaf, kappas_lr_gaf),
        ("RP", rp_tr, rp_te, oof_lr_rp, kappas_lr_rp),
        ("GAF+RP", np.hstack([gaf_tr, rp_tr]), np.hstack([gaf_te, rp_te]), oof_lr_gafrp, kappas_lr_gafrp),
    ]:
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr); Xte_s = sc.transform(Xte)
        clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
        clf.fit(Xtr_s, ytr)
        proba = clf.predict_proba(Xte_s)[:,1]
        store_oof[te] = proba
        pred = (proba >= 0.5).astype(int)
        k = cohen_kappa_score(yte, pred)
        store_k.append(k)
        print(f"  [LR {name}] fold kappa={k:.4f}", flush=True)

    # CNN (3 architectures, GAF padded only -- best representation)
    Xtr_img = gaf_tr.reshape(-1,1,40,40).astype(np.float32)
    Xte_img = gaf_te.reshape(-1,1,40,40).astype(np.float32)
    for name, model_cls, store_oof, store_k in [
        ("CNN-A", CNN_A, oof_cnnA, kappas_cnnA),
        ("CNN-B", CNN_B, oof_cnnB, kappas_cnnB),
        ("CNN-C", CNN_C, oof_cnnC, kappas_cnnC),
    ]:
        proba = train_cnn_fold(model_cls, Xtr_img, ytr, Xte_img)
        store_oof[te] = proba
        pred = (proba >= 0.5).astype(int)
        k = cohen_kappa_score(yte, pred)
        store_k.append(k)
        print(f"  [{name}] fold kappa={k:.4f}", flush=True)

print("\n=== FOLD-WISE STANDARDIZATION RESULTS (LEAKAGE-FREE), N=8000 ===", flush=True)
results = {}
for name, oof, ks in [
    ("LR_GAF", oof_lr_gaf, kappas_lr_gaf), ("LR_RP", oof_lr_rp, kappas_lr_rp), ("LR_GAF+RP", oof_lr_gafrp, kappas_lr_gafrp),
    ("CNN-A", oof_cnnA, kappas_cnnA), ("CNN-B", oof_cnnB, kappas_cnnB), ("CNN-C", oof_cnnC, kappas_cnnC),
]:
    pooled_auc = roc_auc_score(y_big, oof)
    mean_k = float(np.mean(ks))
    print(f"[{name}] mean fold kappa={mean_k:.4f}, pooled OOF AUC={pooled_auc:.4f}", flush=True)
    results[name] = {"mean_kappa": mean_k, "pooled_auc": float(pooled_auc)}
    np.save(f"{OUT}/oof_foldwise_{name.replace('+','_')}.npy", oof)

with open(f"{OUT}/bigN_foldwise_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nDONE pipelineG (fold-wise standardization)", flush=True)
