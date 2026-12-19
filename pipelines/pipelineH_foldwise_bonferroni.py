import numpy as np, json
from sklearn.metrics import roc_auc_score

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"
y_big = np.load(f"{OUT}/y_big.npy")
oof_baseline = np.load(f"{OUT}/oof_baseline_big.npy")

architectures = {
    "CNN-A": np.load(f"{OUT}/oof_foldwise_CNN-A.npy"),
    "CNN-B": np.load(f"{OUT}/oof_foldwise_CNN-B.npy"),
    "CNN-C": np.load(f"{OUT}/oof_foldwise_CNN-C.npy"),
}
auc_baseline = roc_auc_score(y_big, oof_baseline)
print(f"Baseline pooled OOF AUC = {auc_baseline:.4f}\n", flush=True)

rng = np.random.default_rng(42)
pos_idx = np.where(y_big == 1)[0]; neg_idx = np.where(y_big == 0)[0]
n_boot = 2000
BONF_THRESH = 0.05 / 3
boot_pos = [rng.choice(pos_idx, size=len(pos_idx), replace=True) for _ in range(n_boot)]
boot_neg = [rng.choice(neg_idx, size=len(neg_idx), replace=True) for _ in range(n_boot)]

results = {}
for name, oof_cnn in architectures.items():
    auc_cnn = roc_auc_score(y_big, oof_cnn)
    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([boot_pos[b], boot_neg[b]])
        yb = y_big[idx]
        diffs[b] = roc_auc_score(yb, oof_cnn[idx]) - roc_auc_score(yb, oof_baseline[idx])
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_raw = max(2 * min((diffs > 0).mean(), (diffs < 0).mean()), 1.0/n_boot)
    sig_bonf = p_raw < BONF_THRESH
    print(f"[{name}] AUC={auc_cnn:.4f}, diff={auc_cnn-auc_baseline:+.4f}, 95% CI=[{ci_lo:+.4f},{ci_hi:+.4f}], p~{p_raw:.4f}, Bonferroni-sig={sig_bonf}", flush=True)
    results[name] = {"auc": float(auc_cnn), "diff": float(auc_cnn-auc_baseline), "ci_95":[float(ci_lo),float(ci_hi)], "p_raw": float(p_raw), "sig_bonferroni": bool(sig_bonf)}

with open(f"{OUT}/bigN_foldwise_bonferroni_results.json", "w") as f:
    json.dump({"baseline_auc": float(auc_baseline), "architectures": results}, f, indent=2)
print("DONE pipelineH", flush=True)
