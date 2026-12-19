"""Retrain 2/5/7-feature LR baselines and CNN-A/B/C under the training-fold-derived
item-cutoff label (label_mean10_trainfold_cutoff_oof.npy from 07_fold_cutoff_sensitivity.py),
using the identical 8000-student sample, 5 outer folds, architectures, and training
settings as 03_retrain_labels.py. Answers audit item 5: whether using item cutoffs
computed only from each training fold (6,400 students) rather than the full
591,885-student population changes model training and evaluation. Checkpoints after
each fold/model and skips completed conditions on restart, as in 03_retrain_labels.py.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score, confusion_matrix, brier_score_loss
from sklearn.preprocessing import StandardScaler

SRC = Path("/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/derived_outputs/GAF_RP_System1System2_pilot")
OUT = Path(__file__).resolve().parent
LABEL_NAME = "trainfoldcutoff"


def to_unit(x):
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-9:
        return np.zeros_like(x)
    return 2 * (x - mn) / (mx - mn) - 1


def gaf(x):
    xs = np.clip(to_unit(x).astype(np.float64), -1, 1)
    phi = np.arccos(xs)
    return np.cos(phi[:, None] + phi[None, :])


def downsample(img, size):
    n = img.shape[0]
    idx = np.linspace(0, n, size + 1).astype(int)
    out = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            block = img[idx[i]:idx[i + 1], idx[j]:idx[j + 1]]
            out[i, j] = block.mean() if block.size else 0.0
    return out


def make_padded_gaf(tt_subset, item_mean, item_std):
    z = (tt_subset - item_mean) / item_std
    mask = np.isnan(z)
    z_filled = np.clip(np.where(mask, 0.0, z), -4, 4)
    n = z_filled.shape[0]
    feats = np.zeros((n, 40 * 40), dtype=np.float32)
    for i in range(n):
        feats[i] = downsample(gaf(z_filled[i]), 40).ravel()
    return feats


class CNN_A(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * 4 * 4, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))

    def forward(self, x):
        return self.fc(self.conv(x))


class CNN_B(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))

    def forward(self, x):
        return self.fc(self.conv(x))


class CNN_C(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 2 * 2, 32), nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, 2))

    def forward(self, x):
        return self.fc(self.conv(x))


def train_cnn_fold(model_cls, Xtr_img, ytr, Xte_img, epochs=20, lr=1e-3, bs=128, seed=42):
    torch.manual_seed(seed)
    mu, sd = Xtr_img.mean(), Xtr_img.std() + 1e-6
    Xtr_img = (Xtr_img - mu) / sd
    Xte_img = (Xte_img - mu) / sd
    model = model_cls()
    cc = np.bincount(ytr, minlength=2)
    w = torch.tensor([1.0 / max(cc[0], 1), 1.0 / max(cc[1], 1)], dtype=torch.float32)
    w = w / w.sum() * 2
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t = torch.tensor(Xtr_img)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xte_t = torch.tensor(Xte_img)
    model.train()
    n = Xtr_t.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = crit(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        proba = torch.softmax(model(Xte_t), dim=1)[:, 1].numpy()
    return proba


sel = np.load(OUT / 'sample_index_8000.npy')
fold_id = np.load(OUT / 'fold_8000.npy')
tt_full = np.load(SRC / "tt_masked_keep.npy")
tt_big = tt_full[sel].astype(np.float32)
y = np.load(OUT / 'label_mean10_trainfold_cutoff_oof.npy').astype(int)
assert len(y) == 8000 and set(np.unique(y)) <= {0, 1}
print(f"trainfold-cutoff label: {y.sum()} positive of {len(y)} ({y.mean()*100:.2f}%)", flush=True)
torch.use_deterministic_algorithms(True)
models = [('CNN-A', CNN_A), ('CNN-B', CNN_B), ('CNN-C', CNN_C)]


def checkpoint(name, test, prob):
    path = OUT / f'oof_{name}.npy'
    arr = np.load(path) if path.exists() else np.full(8000, np.nan)
    arr[test] = prob
    tmp = OUT / f'oof_{name}.tmp.npy'
    np.save(tmp, arr)
    tmp.replace(path)


for fi in range(5):
    tr = np.flatnonzero(fold_id != fi)
    te = np.flatnonzero(fold_id == fi)
    xtr, xte = tt_big[tr], tt_big[te]
    item_mean = np.nanmean(xtr, axis=0)
    item_std = np.nanstd(xtr, axis=0)
    item_std[item_std == 0] = 1
    image_path = OUT / f'gaf_fold{fi}.npy'
    all_img = np.load(image_path, mmap_mode='r') if image_path.exists() else make_padded_gaf(tt_big, item_mean, item_std)
    if not image_path.exists():
        np.save(image_path, all_img)
    image_tr = np.asarray(all_img[tr]).reshape(-1, 1, 40, 40)
    image_te = np.asarray(all_img[te]).reshape(-1, 1, 40, 40)
    base = [np.nanmean(tt_big, axis=1), np.nanstd(tt_big, axis=1),
            np.nanmedian(tt_big, axis=1), np.nanpercentile(tt_big, 25, axis=1),
            np.isfinite(tt_big).sum(axis=1)]
    safe_mean = np.where(item_mean > 0, item_mean, np.nan)
    ratio = tt_big / safe_mean
    base += [np.nanmean(ratio, axis=1), np.nanstd(ratio, axis=1)]
    features = np.column_stack(base)
    for nf in [2, 5, 7]:
        name = f'LR{nf}_{LABEL_NAME}'
        marker = OUT / f'done_{name}_fold{fi}.json'
        if marker.exists():
            continue
        sc = StandardScaler()
        a = sc.fit_transform(features[tr, :nf])
        b = sc.transform(features[te, :nf])
        clf = LogisticRegression(C=.1, class_weight='balanced', max_iter=2000, random_state=42)
        clf.fit(a, y[tr])
        checkpoint(name, te, clf.predict_proba(b)[:, 1])
        marker.write_text(json.dumps({'fold': fi, 'n_test': len(te)}))
        print('saved', name, 'fold', fi, flush=True)
    for mi, (model_name, model_cls) in enumerate(models):
        name = f'{LABEL_NAME}_{model_name}'
        marker = OUT / f'done_{name}_fold{fi}.json'
        if marker.exists():
            continue
        seed = 300000 + fi * 100 + mi
        prob = train_cnn_fold(model_cls, image_tr, y[tr], image_te, seed=seed)
        checkpoint(name, te, prob)
        marker.write_text(json.dumps({'fold': fi, 'n_test': len(te), 'seed': seed}))
        print('saved', name, 'fold', fi, 'seed', seed, flush=True)

rows = []
for name in [f'LR{nf}_{LABEL_NAME}' for nf in [2, 5, 7]] + [f'{LABEL_NAME}_{m}' for m, _ in models]:
    p = np.load(OUT / f'oof_{name}.npy')
    assert np.isfinite(p).all()
    pred = p >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rows.append({
        'label': LABEL_NAME, 'model': name, 'n': len(y), 'n_positive': int(y.sum()),
        'auc': float(roc_auc_score(y, p)),
        'pooled_kappa': float(cohen_kappa_score(y, pred)),
        'mean_fold_kappa': float(np.mean([cohen_kappa_score(y[fold_id == i], pred[fold_id == i]) for i in range(5)])),
        'sensitivity': float(tp / (tp + fn)), 'specificity': float(tn / (tn + fp)),
        'brier': float(brier_score_loss(y, p)),
    })
import csv
with open(OUT / 'retraining_metrics_trainfoldcutoff.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print('complete: 15 CNN fits, 15 LR fits under training-fold-derived cutoff label', flush=True)
