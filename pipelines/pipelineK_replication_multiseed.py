"""
Replication check: does the CNN-vs-two-feature-baseline AUC advantage (Table 3 /
pipelineG_foldwise.py result) hold across independent 8,000-student draws from the
same 591,885-student analytic population, or is it an artifact of the single seed=123
sample used in the paper?

Design choices, stated explicitly:
- Reuses the already-computed full-population TT matrix and response-time-based label
  (tt_masked_keep.npy, label_full_rapidguesser.npy) exactly as pipelineA/paper did.
  The item cutoffs behind the label were computed once on the full population before
  any sampling -- this script does not change that, so it inherits the same label
  properties/limitations already documented in the paper.
- For each seed, draws a fresh stratified N=8,000 sample (same stratification logic as
  pipelineA_bigsample.py), builds PADDED GAF images only (the representation used for
  the CNN comparison), with fold-wise (leakage-free) standardization as in
  pipelineG_foldwise.py.
- Trains the same baseline (2-feature mean/SD logistic regression) and the same three
  CNN architectures (CNN-A/B/C) under the same 5-fold stratified CV protocol
  (shuffle=True, random_state=42 for the fold split itself -- only the SAMPLE differs
  across reps, not the CV mechanics).
- Does not touch RP, no-pad representations, or the richer baselines -- out of scope
  for this replication check (see conversation).
- Writes one JSON per seed plus a combined summary. Does not overwrite any existing
  pipeline script or result file.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SRC = Path("/private/tmp/claude-501/s/226128063520/scratchpad")
OUT = Path("/Users/mrved/Desktop/PISA_GAF_RP_Pipeline_Scripts/replication_outputs")
OUT.mkdir(exist_ok=True)

N_TARGET = 8000
SEEDS = [123, 7, 2024, 555, 999]  # 123 = original paper sample; 4 independent redraws
N_BOOT = 2000
RNG_BOOT = np.random.default_rng(42)  # fixed across reps so CIs are comparable

print("Loading full-population TT matrix + response-time-based label ...", flush=True)
tt_full = np.load(SRC / "tt_masked_keep.npy")          # (591885, 605)
lab_full = np.load(SRC / "label_full_rapidguesser.npy")  # float, NaN or 0/1
valid = ~np.isnan(lab_full)
idx_valid = np.where(valid)[0]
y_valid = lab_full[idx_valid].astype(int)
pos_idx = idx_valid[y_valid == 1]
neg_idx = idx_valid[y_valid == 0]
pos_rate = len(pos_idx) / len(idx_valid)
print(f"Analytic population: {len(idx_valid)} students, {pos_rate*100:.2f}% rapid guessers", flush=True)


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


def paired_bootstrap_delta_auc(y, oof_model, oof_baseline, n_boot=N_BOOT, rng=RNG_BOOT):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        samp = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        auc_m = roc_auc_score(y[samp], oof_model[samp])
        auc_b = roc_auc_score(y[samp], oof_baseline[samp])
        deltas[b] = auc_m - auc_b
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_two_sided = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return float(lo), float(hi), float(p_two_sided)


all_results = {}

for seed in SEEDS:
    t0 = time.time()
    print(f"\n========== SEED {seed} ==========", flush=True)
    rng = np.random.default_rng(seed)
    n_pos = int(round(N_TARGET * pos_rate))
    n_neg = N_TARGET - n_pos
    sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    sel_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    sel = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(sel)

    tt_big = tt_full[sel].astype(np.float32)
    y_big = lab_full[sel].astype(int)
    N = len(y_big)
    print(f"  N={N}, RapidGuesser={y_big.sum()} ({y_big.mean()*100:.2f}%)", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(tt_big, y_big))

    oof_baseline = np.zeros(N)
    oof_cnnA = np.zeros(N)
    oof_cnnB = np.zeros(N)
    oof_cnnC = np.zeros(N)
    k_baseline, k_cnnA, k_cnnB, k_cnnC = [], [], [], []

    for fi, (tr, te) in enumerate(folds):
        print(f"  --- fold {fi+1}/5 ---", flush=True)
        item_mean = np.nanmean(tt_big[tr], axis=0)
        item_std = np.nanstd(tt_big[tr], axis=0)
        item_std[item_std == 0] = 1.0

        # two-feature baseline: mean/SD of raw (untransformed) TT, fold-fit scaler
        mean_tr = np.nanmean(tt_big[tr], axis=1)
        sd_tr = np.nanstd(tt_big[tr], axis=1)
        mean_te = np.nanmean(tt_big[te], axis=1)
        sd_te = np.nanstd(tt_big[te], axis=1)
        Xb_tr = np.column_stack([mean_tr, sd_tr])
        Xb_te = np.column_stack([mean_te, sd_te])
        sc = StandardScaler()
        Xb_tr_s = sc.fit_transform(Xb_tr)
        Xb_te_s = sc.transform(Xb_te)
        clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
        clf.fit(Xb_tr_s, y_big[tr])
        proba_b = clf.predict_proba(Xb_te_s)[:, 1]
        oof_baseline[te] = proba_b
        k_baseline.append(cohen_kappa_score(y_big[te], (proba_b >= 0.5).astype(int)))

        gaf_tr = make_padded_gaf(tt_big[tr], item_mean, item_std)
        gaf_te = make_padded_gaf(tt_big[te], item_mean, item_std)
        Xtr_img = gaf_tr.reshape(-1, 1, 40, 40).astype(np.float32)
        Xte_img = gaf_te.reshape(-1, 1, 40, 40).astype(np.float32)

        for name, model_cls, store_oof, store_k in [
            ("CNN-A", CNN_A, oof_cnnA, k_cnnA),
            ("CNN-B", CNN_B, oof_cnnB, k_cnnB),
            ("CNN-C", CNN_C, oof_cnnC, k_cnnC),
        ]:
            proba = train_cnn_fold(model_cls, Xtr_img, y_big[tr], Xte_img, seed=42)
            store_oof[te] = proba
            k = cohen_kappa_score(y_big[te], (proba >= 0.5).astype(int))
            store_k.append(k)
            print(f"    [{name}] fold kappa={k:.4f}", flush=True)

    auc_baseline = roc_auc_score(y_big, oof_baseline)
    seed_result = {"N": N, "pos_rate": float(y_big.mean()), "baseline": {
        "mean_kappa": float(np.mean(k_baseline)), "pooled_auc": float(auc_baseline)}}

    for name, oof, ks in [("CNN-A", oof_cnnA, k_cnnA), ("CNN-B", oof_cnnB, k_cnnB), ("CNN-C", oof_cnnC, k_cnnC)]:
        auc_m = roc_auc_score(y_big, oof)
        lo, hi, p = paired_bootstrap_delta_auc(y_big, oof, oof_baseline)
        seed_result[name] = {
            "mean_kappa": float(np.mean(ks)),
            "pooled_auc": float(auc_m),
            "delta_auc_vs_baseline": float(auc_m - auc_baseline),
            "delta_auc_ci95": [lo, hi],
            "delta_auc_boot_p": p,
        }
        print(f"  [{name}] AUC={auc_m:.4f} baseline={auc_baseline:.4f} "
              f"delta={auc_m-auc_baseline:+.4f} CI=[{lo:+.4f},{hi:+.4f}] p={p:.4f}", flush=True)

    all_results[str(seed)] = seed_result
    with open(OUT / f"seed_{seed}_result.json", "w") as f:
        json.dump(seed_result, f, indent=2)
    print(f"  seed {seed} done in {time.time()-t0:.0f}s", flush=True)

with open(OUT / "replication_summary.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("\n=== SUMMARY ACROSS SEEDS ===", flush=True)
for model in ["CNN-A", "CNN-B", "CNN-C"]:
    deltas = [all_results[s][model]["delta_auc_vs_baseline"] for s in all_results]
    aucs = [all_results[s][model]["pooled_auc"] for s in all_results]
    print(f"{model}: AUC mean={np.mean(aucs):.4f} sd={np.std(aucs):.4f} | "
          f"delta mean={np.mean(deltas):+.4f} sd={np.std(deltas):.4f} "
          f"min={np.min(deltas):+.4f} max={np.max(deltas):+.4f}", flush=True)

print("\nDONE pipelineK (multi-seed replication)", flush=True)
