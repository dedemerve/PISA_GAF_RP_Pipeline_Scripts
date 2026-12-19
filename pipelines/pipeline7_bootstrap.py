import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

torch.manual_seed(42)
np.random.seed(42)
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
N = len(y)

mean_tt = np.nanmean(tt_sample, axis=1)
std_tt = np.nanstd(tt_sample, axis=1)
baseline_feat = np.column_stack([mean_tt, std_tt])

gaf_pad_flat = np.load(f"{OUT}/gaf_feats.npy")
gaf_pad_img = gaf_pad_flat.reshape(-1, 1, 40, 40).astype(np.float32)

class SimpleCNN(nn.Module):
    def __init__(self, in_ch=1):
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

print("Generating out-of-fold predicted probabilities (same 5-fold CV splits) for:", flush=True)
print("  (A) BASELINE: logistic regression on [mean_TT, std_TT]", flush=True)
print("  (B) GAF padded CNN", flush=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_baseline = np.zeros(N)
oof_cnn = np.zeros(N)

for fold, (tr, te) in enumerate(skf.split(baseline_feat, y)):
    # (A) baseline logistic regression
    scaler = StandardScaler()
    Xtr_b = scaler.fit_transform(baseline_feat[tr])
    Xte_b = scaler.transform(baseline_feat[te])
    clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
    clf.fit(Xtr_b, y[tr])
    oof_baseline[te] = clf.predict_proba(Xte_b)[:, 1]

    # (B) GAF padded CNN
    Xtr_i, Xte_i = gaf_pad_img[tr], gaf_pad_img[te]
    ytr = y[tr]
    mu, sd = Xtr_i.mean(), Xtr_i.std() + 1e-6
    Xtr_i = (Xtr_i - mu) / sd
    Xte_i = (Xte_i - mu) / sd

    model = SimpleCNN()
    class_counts = np.bincount(ytr, minlength=2)
    w = torch.tensor([1.0/max(class_counts[0],1), 1.0/max(class_counts[1],1)], dtype=torch.float32)
    w = w / w.sum() * 2
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    Xtr_t = torch.tensor(Xtr_i); ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xte_t = torch.tensor(Xte_i)

    model.train()
    n = Xtr_t.shape[0]
    bs = 64
    for ep in range(25):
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
        proba = torch.softmax(model(Xte_t), dim=1)[:, 1].numpy()
    oof_cnn[te] = proba
    print(f"  fold {fold+1}/5 done", flush=True)

auc_baseline = roc_auc_score(y, oof_baseline)
auc_cnn = roc_auc_score(y, oof_cnn)
print(f"\nOut-of-fold AUC: baseline={auc_baseline:.4f}, GAF-padded-CNN={auc_cnn:.4f}, diff(CNN-baseline)={auc_cnn-auc_baseline:.4f}", flush=True)

np.save(f"{OUT}/oof_baseline_proba.npy", oof_baseline)
np.save(f"{OUT}/oof_gafcnn_proba.npy", oof_cnn)
np.save(f"{OUT}/oof_y.npy", y)

print("\nBootstrap CI (2000 resamples, paired, stratified by class) for AUC difference ...", flush=True)
rng = np.random.default_rng(42)
n_boot = 2000
diffs = np.zeros(n_boot)
idx_all = np.arange(N)
pos_idx = idx_all[y == 1]
neg_idx = idx_all[y == 0]

for b in range(n_boot):
    pos_s = rng.choice(pos_idx, size=len(pos_idx), replace=True)
    neg_s = rng.choice(neg_idx, size=len(neg_idx), replace=True)
    s = np.concatenate([pos_s, neg_s])
    y_s = y[s]
    try:
        auc_b = roc_auc_score(y_s, oof_baseline[s])
        auc_c = roc_auc_score(y_s, oof_cnn[s])
        diffs[b] = auc_c - auc_b
    except ValueError:
        diffs[b] = np.nan

diffs = diffs[~np.isnan(diffs)]
ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
p_value_approx = 2 * min((diffs > 0).mean(), (diffs < 0).mean())

print(f"Bootstrap mean diff (CNN - baseline): {diffs.mean():.4f}", flush=True)
print(f"95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]", flush=True)
print(f"Approx two-sided p-value (sign test on bootstrap distribution): {p_value_approx:.4f}", flush=True)
if ci_lo <= 0 <= ci_hi:
    print("=> CI includes 0: fark istatistiksel olarak ANLAMLI DEĞİL (baseline ile CNN arasında).", flush=True)
else:
    print("=> CI 0'ı içermiyor: fark istatistiksel olarak ANLAMLI.", flush=True)
print("DONE", flush=True)
