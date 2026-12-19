import numpy as np, json
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"
tt_big = np.load(f"{OUT}/tt_big.npy")
y_big = np.load(f"{OUT}/y_big.npy")
best_cnn_oof = np.load(f"{OUT}/oof_best_cnn_big.npy")
with open(f"{OUT}/bigN_cnn_results.json") as f:
    cnn_res = json.load(f)
best_name = cnn_res["best"]

mean_tt = np.nanmean(tt_big, axis=1)
std_tt = np.nanstd(tt_big, axis=1)
baseline_feat = np.column_stack([mean_tt, std_tt])

# out-of-fold baseline predictions, SAME split as CNN (StratifiedKFold(5, shuffle=True, random_state=42))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_baseline = np.zeros(len(y_big))
for tr, te in skf.split(baseline_feat, y_big):
    sc = StandardScaler()
    Xtr = sc.fit_transform(baseline_feat[tr]); Xte = sc.transform(baseline_feat[te])
    clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
    clf.fit(Xtr, y_big[tr])
    oof_baseline[te] = clf.predict_proba(Xte)[:,1]

auc_baseline = roc_auc_score(y_big, oof_baseline)
auc_cnn = roc_auc_score(y_big, best_cnn_oof)
print(f"Out-of-fold AUC: baseline={auc_baseline:.4f}, best CNN ({best_name})={auc_cnn:.4f}, diff={auc_cnn-auc_baseline:+.4f}", flush=True)

# paired, class-stratified bootstrap on AUC difference
rng = np.random.default_rng(42)
pos_idx = np.where(y_big == 1)[0]
neg_idx = np.where(y_big == 0)[0]
n_boot = 2000
diffs = np.zeros(n_boot)
for b in range(n_boot):
    sp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
    sn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
    idx = np.concatenate([sp, sn])
    yb = y_big[idx]
    a_base = roc_auc_score(yb, oof_baseline[idx])
    a_cnn = roc_auc_score(yb, best_cnn_oof[idx])
    diffs[b] = a_cnn - a_base

ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
p_two_sided = 2 * min((diffs > 0).mean(), (diffs < 0).mean())
print(f"Bootstrap (n=2000) mean diff={diffs.mean():+.4f}, 95% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}]", flush=True)
print(f"Approximate two-sided p-value ~ {p_two_sided:.4f}", flush=True)
sig = "ANLAMLI (CI sıfırı içermiyor)" if (ci_lo > 0 or ci_hi < 0) else "ANLAMSIZ (CI sıfırı içeriyor)"
print(f"Sonuç: {sig}", flush=True)

np.save(f"{OUT}/oof_baseline_big.npy", oof_baseline)
with open(f"{OUT}/bigN_bootstrap_results.json", "w") as f:
    json.dump({
        "auc_baseline": auc_baseline, "auc_cnn": auc_cnn, "best_cnn_arch": best_name,
        "diff": auc_cnn - auc_baseline, "boot_mean_diff": float(diffs.mean()),
        "ci_95": [float(ci_lo), float(ci_hi)], "p_approx": float(p_two_sided),
        "significant": bool(ci_lo > 0 or ci_hi < 0)
    }, f, indent=2)
print("DONE pipelineD", flush=True)
