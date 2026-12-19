"""
Follow-up to pipelineI, requested after review of its Part A results:

1. Persist the 5-feature ("shape-only": mean, SD, median, Q25, valid-item count -- no
   item-relative ratio terms) baseline as its own script with its OOF predictions saved,
   not just a summary JSON number.
2. Compute a paired, class-stratified bootstrap (same procedure/seed as pipelineH:
   random_state=42, 2000 resamples) for DeltaAUC of the 5-feature and 7-feature baselines
   each against CNN-B (the strongest CNN by pooled AUC), using the same stored OOF arrays.

Does not modify main-3.tex, any original pipeline script, or any original derived_outputs
file. Reads from derived_outputs/GAF_RP_System1System2_pilot/ (original, read-only) and
derived_outputs/audit_additions_2026-12-16/ (this session's own prior additions).
Writes only new files into derived_outputs/audit_additions_2026-12-16/.
"""
import numpy as np, json
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, cohen_kappa_score

IN_DIR = "/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/derived_outputs/GAF_RP_System1System2_pilot"
OUT_DIR = "/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/derived_outputs/audit_additions_2026-12-16"

tt_big = np.load(f"{IN_DIR}/tt_big.npy")
y_big = np.load(f"{IN_DIR}/y_big.npy")
oof_cnnB = np.load(f"{IN_DIR}/oof_foldwise_CNN-B.npy")
oof_richer7 = np.load(f"{OUT_DIR}/oof_richer_baseline_7feat.npy")  # from pipelineI, already persisted
N = len(y_big)

with np.errstate(invalid="ignore"):
    mean_tt = np.nanmean(tt_big, axis=1)
    std_tt = np.nanstd(tt_big, axis=1)
    median_tt = np.nanmedian(tt_big, axis=1)
    q25_tt = np.nanpercentile(tt_big, 25, axis=1)
valid_count = (~np.isnan(tt_big)).sum(axis=1).astype(np.float64)

feat5 = np.column_stack([mean_tt, std_tt, median_tt, q25_tt, valid_count])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_5feat = np.zeros(N)
fold_kappas, fold_aucs = [], []
for tr, te in skf.split(feat5, y_big):
    sc = StandardScaler()
    Xtr = sc.fit_transform(feat5[tr]); Xte = sc.transform(feat5[te])
    clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
    clf.fit(Xtr, y_big[tr])
    proba = clf.predict_proba(Xte)[:, 1]
    oof_5feat[te] = proba
    fold_kappas.append(cohen_kappa_score(y_big[te], (proba >= 0.5).astype(int)))
    fold_aucs.append(roc_auc_score(y_big[te], proba))

pooled_auc_5feat = roc_auc_score(y_big, oof_5feat)
mean_fold_kappa_5feat = float(np.mean(fold_kappas))
print(f"[5-feature baseline, persisted] pooled AUC={pooled_auc_5feat:.5f}  mean-fold kappa={mean_fold_kappa_5feat:.5f}", flush=True)

np.save(f"{OUT_DIR}/oof_baseline5feat_shapeonly.npy", oof_5feat)

pooled_auc_7feat = roc_auc_score(y_big, oof_richer7)
auc_cnnB = roc_auc_score(y_big, oof_cnnB)
print(f"[7-feature baseline, re-check]  pooled AUC={pooled_auc_7feat:.5f}", flush=True)
print(f"[CNN-B]                         pooled AUC={auc_cnnB:.5f}", flush=True)
print(f"diff 5feat - CNN-B = {pooled_auc_5feat-auc_cnnB:+.5f}", flush=True)
print(f"diff 7feat - CNN-B = {pooled_auc_7feat-auc_cnnB:+.5f}", flush=True)

# ---- paired, class-stratified bootstrap vs CNN-B, identical procedure/seed to pipelineH ----
rng = np.random.default_rng(42)
pos_idx = np.where(y_big == 1)[0]; neg_idx = np.where(y_big == 0)[0]
n_boot = 2000
boot_pos = [rng.choice(pos_idx, size=len(pos_idx), replace=True) for _ in range(n_boot)]
boot_neg = [rng.choice(neg_idx, size=len(neg_idx), replace=True) for _ in range(n_boot)]

def paired_bootstrap(oof_a, oof_b, name):
    """diff = AUC(a) - AUC(b), resampled jointly."""
    observed_diff = roc_auc_score(y_big, oof_a) - roc_auc_score(y_big, oof_b)
    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([boot_pos[b], boot_neg[b]])
        yb = y_big[idx]
        diffs[b] = roc_auc_score(yb, oof_a[idx]) - roc_auc_score(yb, oof_b[idx])
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_raw = max(2 * min((diffs > 0).mean(), (diffs < 0).mean()), 1.0 / n_boot)
    print(f"[{name}] observed diff={observed_diff:+.5f}  bootstrap mean diff={np.mean(diffs):+.5f}  "
          f"95% CI=[{ci_lo:+.5f},{ci_hi:+.5f}]  p~{p_raw:.4f}", flush=True)
    return {"observed_diff": float(observed_diff), "bootstrap_mean_diff": float(np.mean(diffs)),
            "ci_95": [float(ci_lo), float(ci_hi)], "p_raw": float(p_raw)}

print("\nPaired bootstrap DeltaAUC vs CNN-B (same seed/procedure as pipelineH, 2000 resamples):", flush=True)
res_5v_cnnB = paired_bootstrap(oof_5feat, oof_cnnB, "5-feat baseline - CNN-B")
res_7v_cnnB = paired_bootstrap(oof_richer7, oof_cnnB, "7-feat baseline - CNN-B")

n_comparisons = 2
bonf_thresh = 0.05 / n_comparisons
print(f"\nBonferroni threshold for these {n_comparisons} new comparisons: {bonf_thresh:.4f}", flush=True)
for name, res in [("5-feat vs CNN-B", res_5v_cnnB), ("7-feat vs CNN-B", res_7v_cnnB)]:
    sig = res["p_raw"] < bonf_thresh
    print(f"  {name}: p={res['p_raw']:.4f}  Bonferroni-sig={sig}", flush=True)

out = {
    "baseline_5feat": {"pooled_auc": float(pooled_auc_5feat), "mean_fold_kappa": mean_fold_kappa_5feat,
                        "fold_kappas": [float(x) for x in fold_kappas], "fold_aucs": [float(x) for x in fold_aucs]},
    "baseline_7feat_recheck": {"pooled_auc": float(pooled_auc_7feat)},
    "cnnB_pooled_auc": float(auc_cnnB),
    "bootstrap_vs_CNN_B": {
        "5feat_minus_CNN-B": res_5v_cnnB,
        "7feat_minus_CNN-B": res_7v_cnnB,
        "bonferroni_threshold_2_comparisons": bonf_thresh,
    },
    "note": "diff = baseline_AUC - CNN-B_AUC. A negative diff with CI excluding zero means "
            "CNN-B is reliably ahead of that baseline; CI spanning zero means not "
            "distinguishable from sampling noise at this N.",
}
with open(f"{OUT_DIR}/partA3_baseline_vs_cnnB_bootstrap.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nDONE pipelineJ.", flush=True)
