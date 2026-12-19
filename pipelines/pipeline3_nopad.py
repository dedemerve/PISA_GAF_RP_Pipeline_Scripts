import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

tt_sample = np.load(f"{OUT}/tt_sample.npy")          # (N, 605), NaN = not administered
labels_sample = np.load(f"{OUT}/labels_sample.npy")  # System1/System2 ground truth (padding-independent)

N, n_items = tt_sample.shape
gt_bin = (labels_sample == "System2").astype(int)

valid_counts = np.sum(~np.isnan(tt_sample), axis=1)
print("Valid item counts per student: min=%d, mean=%.1f, median=%d, max=%d" %
      (valid_counts.min(), valid_counts.mean(), np.median(valid_counts), valid_counts.max()), flush=True)

FIXED_LEN = 64  # resize target for the *real-signal-only* sequence

def resample_to_fixed(x, target_len=FIXED_LEN):
    n = len(x)
    if n == 1:
        return np.full(target_len, x[0], dtype=np.float64)
    xp = np.linspace(0, 1, n)
    xq = np.linspace(0, 1, target_len)
    return np.interp(xq, xp, x)

def to_unit(x):
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-9:
        return np.zeros_like(x)
    return 2 * (x - mn) / (mx - mn) - 1

def gaf(x):
    xs = np.clip(to_unit(x), -1, 1)
    phi = np.arccos(xs)
    return np.cos(phi[:, None] + phi[None, :])

def rp(x, eps_frac=0.1):
    d = np.abs(x[:, None] - x[None, :])
    eps = eps_frac * (d.max() - d.min() + 1e-9)
    return (d <= eps).astype(np.float32)

print("Building no-padding, real-signal-only sequences and GAF/RP images (resized to %dx%d) ..." % (FIXED_LEN, FIXED_LEN), flush=True)
keep_min_items = 5
keep_mask = valid_counts >= keep_min_items
print("Students kept (>=%d real items): %d / %d" % (keep_min_items, keep_mask.sum(), N), flush=True)

tt_k = tt_sample[keep_mask]
gt_bin_k = gt_bin[keep_mask]

gaf_feats = np.zeros((tt_k.shape[0], FIXED_LEN * FIXED_LEN), dtype=np.float32)
rp_feats = np.zeros((tt_k.shape[0], FIXED_LEN * FIXED_LEN), dtype=np.float32)

for i in range(tt_k.shape[0]):
    row = tt_k[i]
    real_vals = row[~np.isnan(row)]  # ONLY administered items, in original test-order, NO zero padding
    # log-transform + per-student z-score (no cross-student imputation needed since no padding)
    lv = np.log1p(real_vals)
    lv = (lv - lv.mean()) / (lv.std() + 1e-9)
    seq = resample_to_fixed(lv, FIXED_LEN)
    g = gaf(seq)
    r = rp(seq)
    gaf_feats[i] = g.ravel()
    rp_feats[i] = r.ravel()
    if (i + 1) % 300 == 0:
        print(f"  {i+1}/{tt_k.shape[0]} done", flush=True)

np.save(f"{OUT}/gaf_feats_nopad.npy", gaf_feats)
np.save(f"{OUT}/rp_feats_nopad.npy", rp_feats)
np.save(f"{OUT}/gt_bin_nopad.npy", gt_bin_k)

def cluster_and_kappa(feats, name):
    pca = PCA(n_components=20, random_state=42)
    zp = pca.fit_transform(feats)
    gmm_img = GaussianMixture(n_components=2, random_state=42, n_init=5)
    raw = gmm_img.fit_predict(zp)
    agree0 = (raw == gt_bin_k).mean()
    agree1 = (raw == (1 - gt_bin_k)).mean()
    if agree1 > agree0:
        raw = 1 - raw
    kappa = cohen_kappa_score(gt_bin_k, raw)
    acc = (raw == gt_bin_k).mean()
    print(f"[{name}] cluster sizes: {np.bincount(raw)}, accuracy(aligned)={acc:.3f}, Cohen's kappa={kappa:.4f}", flush=True)
    return kappa

kg = cluster_and_kappa(gaf_feats, "GAF (no-pad, var-length->resized)")
kr = cluster_and_kappa(rp_feats, "RP (no-pad, var-length->resized)")
kb = cluster_and_kappa(np.hstack([gaf_feats, rp_feats]), "GAF+RP (no-pad)")

THRESH = 0.6
print("\n=== FALSIFICATION TEST, NO-PADDING VERSION (kappa threshold = 0.6) ===", flush=True)
for name, k in [("GAF", kg), ("RP", kr), ("GAF+RP", kb)]:
    verdict = "PASS" if k >= THRESH else "FAIL (falsifiye)"
    print(f"{name}: kappa={k:.4f} -> {verdict}", flush=True)
print("DONE", flush=True)
