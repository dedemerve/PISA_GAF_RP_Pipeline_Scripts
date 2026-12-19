import numpy as np, json
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, roc_auc_score, accuracy_score

torch.manual_seed(42)
np.random.seed(42)
OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

tt_big = np.load(f"{OUT}/tt_big.npy")
y_big = np.load(f"{OUT}/y_big.npy")
gaf_pad = np.load(f"{OUT}/gaf_feats_big.npy")
rp_pad = np.load(f"{OUT}/rp_feats_big.npy")
gaf_np = np.load(f"{OUT}/gaf_feats_nopad_big.npy")
rp_np = np.load(f"{OUT}/rp_feats_nopad_big.npy")
y_np = np.load(f"{OUT}/y_nopad_big.npy")

N = len(y_big)
print(f"N={N}, RapidGuesser={y_big.sum()} ({y_big.mean()*100:.1f}%), Normal={(y_big==0).sum()}", flush=True)

mean_tt = np.nanmean(tt_big, axis=1)
std_tt = np.nanstd(tt_big, axis=1)
baseline_feat = np.column_stack([mean_tt, std_tt])

results = {}

# ============ LAYER 1: unsupervised clustering ============
def cluster_and_kappa(feats, gt, name):
    pca = PCA(n_components=20, random_state=42)
    zp = pca.fit_transform(feats)
    gmm = GaussianMixture(n_components=2, random_state=42, n_init=5)
    raw = gmm.fit_predict(zp)
    a0 = (raw == gt).mean(); a1 = (raw == (1-gt)).mean()
    if a1 > a0: raw = 1 - raw
    k = cohen_kappa_score(gt, raw)
    print(f"[CLUSTER {name}] kappa={k:.4f}", flush=True)
    return k

print("\n=== LAYER 1: unsupervised clustering (N=%d) ===" % N, flush=True)
results['cluster_gaf_pad'] = cluster_and_kappa(gaf_pad, y_big, "GAF padded")
results['cluster_rp_pad'] = cluster_and_kappa(rp_pad, y_big, "RP padded")
results['cluster_gaf_np'] = cluster_and_kappa(gaf_np, y_np, "GAF no-pad")
results['cluster_rp_np'] = cluster_and_kappa(rp_np, y_np, "RP no-pad")

# ============ LAYER 2: logistic regression ============
def lr_cv_test(X, y, name, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, kappas, aucs = [], [], []
    for tr, te in skf.split(X, y):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte); proba = clf.predict_proba(Xte)[:,1]
        accs.append(accuracy_score(y[te], pred))
        kappas.append(cohen_kappa_score(y[te], pred))
        try: aucs.append(roc_auc_score(y[te], proba))
        except ValueError: aucs.append(np.nan)
    k, a = np.mean(kappas), np.nanmean(aucs)
    print(f"[LR {name}] kappa={k:.4f}±{np.std(kappas):.4f}, AUC={a:.3f}±{np.nanstd(aucs):.3f}", flush=True)
    return k, a

print("\n=== LAYER 2: logistic regression, 5-fold CV (N=%d) ===" % N, flush=True)
results['lr_gaf_pad'] = lr_cv_test(gaf_pad, y_big, "GAF padded")
results['lr_rp_pad'] = lr_cv_test(rp_pad, y_big, "RP padded")
results['lr_gafrp_pad'] = lr_cv_test(np.hstack([gaf_pad, rp_pad]), y_big, "GAF+RP padded")
results['lr_gaf_np'] = lr_cv_test(gaf_np, y_np, "GAF no-pad")
results['lr_rp_np'] = lr_cv_test(rp_np, y_np, "RP no-pad")
results['lr_baseline'] = lr_cv_test(baseline_feat, y_big, "BASELINE mean/std TT")

with open(f"{OUT}/bigN_results_layers12.json", "w") as f:
    json.dump({k: (v if isinstance(v, float) else list(v)) for k, v in results.items()}, f, indent=2)
print("\nDONE pipelineB (layers 1-2). CNN (layer 3) runs separately.", flush=True)
