import numpy as np, json
from sklearn.metrics import roc_auc_score

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"
y_big = np.load(f"{OUT}/y_big.npy")
oof_baseline = np.load(f"{OUT}/oof_baseline_big.npy")
with open(f"{OUT}/bigN_cnn_results.json") as f:
    best_name = json.load(f)["best"]
if best_name != "CNN-C":
    raise ValueError(f"oof_best_cnn_big.npy contains {best_name}, not CNN-C")

architectures = {
    "CNN-A (3conv,16-32-32)": np.load(f"{OUT}/oof_cnnA_big.npy"),
    "CNN-B (2conv,32-64)": np.load(f"{OUT}/oof_cnnB_big.npy"),
    "CNN-C (4conv,batchnorm)": np.load(f"{OUT}/oof_best_cnn_big.npy"),
}

auc_baseline = roc_auc_score(y_big, oof_baseline)
print(f"Baseline pooled OOF AUC = {auc_baseline:.4f}\n", flush=True)

rng = np.random.default_rng(42)
pos_idx = np.where(y_big == 1)[0]
neg_idx = np.where(y_big == 0)[0]
n_boot = 2000
N_ARCH = len(architectures)
ALPHA = 0.05
BONF_THRESH = ALPHA / N_ARCH

# pre-generate the SAME bootstrap resample indices for all architectures (paired across architectures too)
boot_pos = [rng.choice(pos_idx, size=len(pos_idx), replace=True) for _ in range(n_boot)]
boot_neg = [rng.choice(neg_idx, size=len(neg_idx), replace=True) for _ in range(n_boot)]

results = {}
for name, oof_cnn in architectures.items():
    auc_cnn = roc_auc_score(y_big, oof_cnn)
    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([boot_pos[b], boot_neg[b]])
        yb = y_big[idx]
        a_base = roc_auc_score(yb, oof_baseline[idx])
        a_cnn = roc_auc_score(yb, oof_cnn[idx])
        diffs[b] = a_cnn - a_base
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_raw = 2 * min((diffs > 0).mean(), (diffs < 0).mean())
    p_raw = max(p_raw, 1.0 / n_boot)  # bootstrap resolution floor
    sig_raw = (ci_lo > 0) or (ci_hi < 0)
    sig_bonf = p_raw < BONF_THRESH
    print(f"[{name}] pooled OOF AUC={auc_cnn:.4f}, diff={auc_cnn-auc_baseline:+.4f}", flush=True)
    print(f"  95% CI=[{ci_lo:+.4f},{ci_hi:+.4f}], raw p~{p_raw:.4f}, raw_sig={sig_raw}, Bonferroni-sig (p<{BONF_THRESH:.4f})={sig_bonf}\n", flush=True)
    results[name] = {
        "pooled_auc": float(auc_cnn), "diff": float(auc_cnn - auc_baseline),
        "ci_95": [float(ci_lo), float(ci_hi)], "p_raw": float(p_raw),
        "sig_raw": bool(sig_raw), "sig_bonferroni": bool(sig_bonf)
    }

with open(f"{OUT}/bigN_bonferroni_results.json", "w") as f:
    json.dump({"baseline_auc": float(auc_baseline), "bonferroni_threshold": BONF_THRESH, "architectures": results}, f, indent=2)
print("DONE pipelineF", flush=True)
