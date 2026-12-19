"""
Survey-design-aware re-analysis of the main N=8,000 (seed=123) CNN-vs-baseline result.

Addresses the limitation flagged in the paper (Section "survey design"): "No
design-adjusted Delta-AUC interval was estimated." This script does NOT retrain on
a different sample; it reruns the identical fold-wise protocol on the identical
seed=123 N=8,000 draw used in Table \ref{tab:cnn}, saves out-of-fold predictions this
time, joins PISA's final student weight (W_FSTUWT) and school id (CNTSCHID) from the
questionnaire file (CY08MSP_STU_QQQ.SAV) by CNTSTUID, and reports three things beyond
the unweighted result already in the paper:

1. Survey-weighted AUC (sample_weight in roc_auc_score) for baseline and each CNN.
2. A pragmatic weighted bootstrap for Delta-AUC: resample students with replacement
   with probability proportional to normalized W_FSTUWT, then compute the (unweighted)
   AUC on each resample. This is NOT PISA's own replicate-weight procedure (BRR/Fay or
   JK2); it approximates the sampling distribution under the weights but does not
   reproduce PISA's official variance estimator. This limitation is stated explicitly
   in the paper text, not hidden.
3. A school-cluster bootstrap for Delta-AUC: resample CNTSCHID clusters (schools) with
   replacement (same number of unique schools as observed), keep all sampled students
   in each resample, and compute unweighted AUC. This captures within-school
   dependence in the label/predictions that an i.i.d. bootstrap ignores, again as an
   approximation, not a full multi-stage design (PSU+weight) variance estimator.

Does not touch any existing pipeline script, result file, or the paper's main tables.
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
SEED = 123  # the main-sample seed used in Table \ref{tab:cnn}
N_BOOT = 2000
RNG_BOOT = np.random.default_rng(42)

print("Loading full-population TT matrix + label + CNTSTUID ...", flush=True)
tt_full = np.load(SRC / "tt_masked_keep.npy")
lab_full = np.load(SRC / "label_full_rapidguesser.npy")
cnt_ids_keep = np.load(SRC / "cnt_ids_keep.npy")  # CNTSTUID, same row order as tt_full

qqq_id = np.load(SRC / "qqq_cntstuid.npy")
qqq_w = np.load(SRC / "qqq_weight.npy")
qqq_cnt = np.load(SRC / "qqq_cnt.npy", allow_pickle=True)
qqq_schid = np.load(SRC / "qqq_cntschid.npy")

id_to_row = {int(cid): i for i, cid in enumerate(qqq_id)}
weight_full = np.full(len(cnt_ids_keep), np.nan)
schid_full = np.full(len(cnt_ids_keep), np.nan)
cnt_full = np.full(len(cnt_ids_keep), None, dtype=object)
matched = 0
for i, cid in enumerate(cnt_ids_keep):
    row = id_to_row.get(int(cid))
    if row is not None:
        weight_full[i] = qqq_w[row]
        schid_full[i] = qqq_schid[row]
        cnt_full[i] = qqq_cnt[row]
        matched += 1
print(f"Matched {matched}/{len(cnt_ids_keep)} students to QQQ weight/school records "
      f"({matched/len(cnt_ids_keep)*100:.2f}%)", flush=True)

valid = ~np.isnan(lab_full)
idx_valid = np.where(valid)[0]
y_valid = lab_full[idx_valid].astype(int)
pos_idx = idx_valid[y_valid == 1]
neg_idx = idx_valid[y_valid == 0]
pos_rate = len(pos_idx) / len(idx_valid)

rng = np.random.default_rng(SEED)
n_pos = int(round(N_TARGET * pos_rate))
n_neg = N_TARGET - n_pos
sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
sel_neg = rng.choice(neg_idx, size=n_neg, replace=False)
sel = np.concatenate([sel_pos, sel_neg])
rng.shuffle(sel)

tt_big = tt_full[sel].astype(np.float32)
y_big = lab_full[sel].astype(int)
w_big = weight_full[sel]
sch_big = schid_full[sel]
N = len(y_big)
unmatched_in_sample = int(np.isnan(w_big).sum())
print(f"N={N}, RapidGuesser={y_big.sum()} ({y_big.mean()*100:.2f}%), "
      f"unmatched weight in this sample={unmatched_in_sample}", flush=True)
if unmatched_in_sample > 0:
    fallback = np.nanmean(w_big)
    w_big = np.where(np.isnan(w_big), fallback, w_big)
    print(f"  (filled {unmatched_in_sample} missing weights with sample mean weight "
          f"{fallback:.4f} -- these students are retained in the unweighted analysis "
          f"but could not be matched to a QQQ weight record)", flush=True)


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


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(tt_big, y_big))

oof_baseline = np.zeros(N)
oof_cnnA = np.zeros(N)
oof_cnnB = np.zeros(N)
oof_cnnC = np.zeros(N)
k_baseline, k_cnnA, k_cnnB, k_cnnC = [], [], [], []

t0 = time.time()
for fi, (tr, te) in enumerate(folds):
    print(f"--- fold {fi+1}/5 ---", flush=True)
    item_mean = np.nanmean(tt_big[tr], axis=0)
    item_std = np.nanstd(tt_big[tr], axis=0)
    item_std[item_std == 0] = 1.0

    mean_tr = np.nanmean(tt_big[tr], axis=1)
    sd_tr = np.nanstd(tt_big[tr], axis=1)
    mean_te = np.nanmean(tt_big[te], axis=1)
    sd_te = np.nanstd(tt_big[te], axis=1)
    sc = StandardScaler()
    Xb_tr_s = sc.fit_transform(np.column_stack([mean_tr, sd_tr]))
    Xb_te_s = sc.transform(np.column_stack([mean_te, sd_te]))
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

print(f"Training done in {time.time()-t0:.0f}s", flush=True)

np.save(OUT / "weighted_oof_baseline.npy", oof_baseline)
np.save(OUT / "weighted_oof_cnnA.npy", oof_cnnA)
np.save(OUT / "weighted_oof_cnnB.npy", oof_cnnB)
np.save(OUT / "weighted_oof_cnnC.npy", oof_cnnC)
np.save(OUT / "weighted_y.npy", y_big)
np.save(OUT / "weighted_w.npy", w_big)
np.save(OUT / "weighted_sch.npy", sch_big)

auc_unw = {
    "baseline": roc_auc_score(y_big, oof_baseline),
    "CNN-A": roc_auc_score(y_big, oof_cnnA),
    "CNN-B": roc_auc_score(y_big, oof_cnnB),
    "CNN-C": roc_auc_score(y_big, oof_cnnC),
}
auc_w = {
    "baseline": roc_auc_score(y_big, oof_baseline, sample_weight=w_big),
    "CNN-A": roc_auc_score(y_big, oof_cnnA, sample_weight=w_big),
    "CNN-B": roc_auc_score(y_big, oof_cnnB, sample_weight=w_big),
    "CNN-C": roc_auc_score(y_big, oof_cnnC, sample_weight=w_big),
}
print("\nUnweighted AUC:", {k: round(v, 4) for k, v in auc_unw.items()}, flush=True)
print("Weighted AUC:  ", {k: round(v, 4) for k, v in auc_w.items()}, flush=True)


def weighted_bootstrap_delta(y, oof_m, oof_b, w, n_boot=N_BOOT, rng=RNG_BOOT):
    p = w / w.sum()
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        samp = rng.choice(n, size=n, replace=True, p=p)
        if len(np.unique(y[samp])) < 2:
            deltas[i] = np.nan
            continue
        deltas[i] = roc_auc_score(y[samp], oof_m[samp]) - roc_auc_score(y[samp], oof_b[samp])
    deltas = deltas[~np.isnan(deltas)]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(deltas))


def school_cluster_bootstrap_delta(y, oof_m, oof_b, sch, n_boot=N_BOOT, rng=RNG_BOOT):
    sch_clean = np.where(np.isnan(sch), -1, sch)
    uniq_sch = np.unique(sch_clean)
    sch_to_idx = {s: np.where(sch_clean == s)[0] for s in uniq_sch}
    n_sch = len(uniq_sch)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.choice(uniq_sch, size=n_sch, replace=True)
        samp = np.concatenate([sch_to_idx[s] for s in chosen])
        if len(np.unique(y[samp])) < 2:
            deltas[i] = np.nan
            continue
        deltas[i] = roc_auc_score(y[samp], oof_m[samp]) - roc_auc_score(y[samp], oof_b[samp])
    deltas = deltas[~np.isnan(deltas)]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(deltas)), int(n_sch)


results = {"auc_unweighted": auc_unw, "auc_weighted": auc_w, "n_matched_weight": matched,
           "n_total": len(cnt_ids_keep), "n_unmatched_in_sample": unmatched_in_sample}
for name, oof in [("CNN-A", oof_cnnA), ("CNN-B", oof_cnnB), ("CNN-C", oof_cnnC)]:
    lo_w, hi_w, mean_w = weighted_bootstrap_delta(y_big, oof, oof_baseline, w_big)
    lo_c, hi_c, mean_c, n_sch = school_cluster_bootstrap_delta(y_big, oof, oof_baseline, sch_big)
    delta_unw = auc_unw[name] - auc_unw["baseline"]
    delta_w = auc_w[name] - auc_w["baseline"]
    results[name] = {
        "delta_auc_unweighted": delta_unw,
        "delta_auc_weighted_point": delta_w,
        "weighted_bootstrap_ci95": [lo_w, hi_w],
        "weighted_bootstrap_mean": mean_w,
        "school_cluster_bootstrap_ci95": [lo_c, hi_c],
        "school_cluster_bootstrap_mean": mean_c,
        "n_unique_schools": n_sch,
    }
    print(f"\n[{name}] unweighted delta={delta_unw:+.4f} | weighted-AUC delta={delta_w:+.4f} "
          f"weighted-bootstrap CI=[{lo_w:+.4f},{hi_w:+.4f}] | "
          f"school-cluster-bootstrap CI=[{lo_c:+.4f},{hi_c:+.4f}] (n_schools={n_sch})", flush=True)

with open(OUT / "weighted_reanalysis_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nDONE pipelineL (survey-weighted / school-cluster re-analysis)", flush=True)
