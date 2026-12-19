import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, roc_auc_score, accuracy_score

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

# ground truth: NT-ratio rapid-guesser label for the padded pilot sample (same order as tt_sample)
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
print("Label distribution (full pilot N=%d): RapidGuesser=%d, Normal=%d" % (len(y), y.sum(), (y==0).sum()), flush=True)

def supervised_cv_test(X, y, name, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, kappas, aucs = [], [], []
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte)
        proba = clf.predict_proba(Xte)[:, 1]
        accs.append(accuracy_score(y[te], pred))
        kappas.append(cohen_kappa_score(y[te], pred))
        try:
            aucs.append(roc_auc_score(y[te], proba))
        except ValueError:
            aucs.append(np.nan)
    print(f"[{name}] 5-fold CV held-out: acc={np.mean(accs):.3f}±{np.std(accs):.3f}, "
          f"kappa={np.mean(kappas):.4f}±{np.std(kappas):.4f}, AUC={np.nanmean(aucs):.3f}±{np.nanstd(aucs):.3f}",
          flush=True)
    return np.mean(kappas), np.mean(aucs)

print("\n=== SUPERVISED TEST (logistic regression on flattened pixels, 5-fold stratified CV, held-out) ===", flush=True)
print("Target: NT-ratio RapidGuesser label (same as unsupervised test)\n", flush=True)

gaf_pad = np.load(f"{OUT}/gaf_feats.npy")
rp_pad = np.load(f"{OUT}/rp_feats.npy")
gaf_np = np.load(f"{OUT}/gaf_feats_nopad.npy")
rp_np = np.load(f"{OUT}/rp_feats_nopad.npy")

results = {}
results["GAF padded"] = supervised_cv_test(gaf_pad, y, "GAF padded")
results["RP padded"] = supervised_cv_test(rp_pad, y, "RP padded")
results["GAF+RP padded"] = supervised_cv_test(np.hstack([gaf_pad, rp_pad]), y, "GAF+RP padded")
results["GAF no-pad"] = supervised_cv_test(gaf_np, y, "GAF no-pad")
results["RP no-pad"] = supervised_cv_test(rp_np, y, "RP no-pad")
results["GAF+RP no-pad"] = supervised_cv_test(np.hstack([gaf_np, rp_np]), y, "GAF+RP no-pad")

# baseline: raw TT summary features only (mean/std of valid TT) -- sanity check that labels/pipeline are learnable at all
mean_tt = np.nanmean(tt_sample, axis=1)
std_tt = np.nanstd(tt_sample, axis=1)
baseline_feat = np.column_stack([mean_tt, std_tt])
results["BASELINE (mean/std TT only)"] = supervised_cv_test(baseline_feat, y, "BASELINE mean/std TT")

THRESH = 0.6
print("\n=== FALSIFICATION TEST — SUPERVISED, HELD-OUT (kappa threshold = 0.6) ===", flush=True)
for name, (k, auc) in results.items():
    verdict = "PASS" if k >= THRESH else "FAIL (falsifiye)"
    print(f"{name}: kappa={k:.4f}, AUC={auc:.3f} -> {verdict}", flush=True)
print("DONE", flush=True)
