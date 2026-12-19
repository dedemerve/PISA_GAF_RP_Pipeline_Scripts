import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score
from sklearn.decomposition import PCA

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

tt_sample = np.load(f"{OUT}/tt_sample.npy")        # (N, 605), NaN = not administered/missing
labels_sample = np.load(f"{OUT}/labels_sample.npy")  # System1/System2 (from full-population GMM)
ids_sample = np.load(f"{OUT}/ids_sample.npy")

N, n_items = tt_sample.shape
print("Pilot sample:", tt_sample.shape, flush=True)

# --- Step: build per-student 1D vector: z-score using population-level (per-item) stats,
#     pad/mask missing items with 0 after scaling (mask = "neutral" value) ---
item_mean = np.nanmean(tt_sample, axis=0)
item_std = np.nanstd(tt_sample, axis=0)
item_std[item_std == 0] = 1.0

z = (tt_sample - item_mean) / item_std
mask = np.isnan(z)
z_filled = np.where(mask, 0.0, z)   # pad missing items with neutral 0 after z-scoring
# clip extreme outliers to keep GAF well-behaved
z_filled = np.clip(z_filled, -4, 4)

print("Missing-item rate in pilot sample:", mask.mean(), flush=True)

def to_unit(x):
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-9:
        return np.zeros_like(x)
    return 2 * (x - mn) / (mx - mn) - 1

def gaf(x):
    xs = to_unit(x).astype(np.float64)
    xs = np.clip(xs, -1, 1)
    phi = np.arccos(xs)
    # GASF
    return np.cos(phi[:, None] + phi[None, :])

def rp(x, eps_frac=0.1):
    d = np.abs(x[:, None] - x[None, :])
    eps = eps_frac * (d.max() - d.min() + 1e-9)
    return (d <= eps).astype(np.float32)

def downsample(img, size=40):
    n = img.shape[0]
    idx = np.linspace(0, n, size + 1).astype(int)
    out = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            block = img[idx[i]:idx[i+1], idx[j]:idx[j+1]]
            out[i, j] = block.mean() if block.size else 0.0
    return out

print("STEP 4: generating GAF + RP images per student (downsampled 40x40) ...", flush=True)
gaf_feats = np.zeros((N, 40 * 40), dtype=np.float32)
rp_feats = np.zeros((N, 40 * 40), dtype=np.float32)
for i in range(N):
    g = gaf(z_filled[i])
    r = rp(z_filled[i])
    gaf_feats[i] = downsample(g, 40).ravel()
    rp_feats[i] = downsample(r, 40).ravel()
    if (i + 1) % 300 == 0:
        print(f"  {i+1}/{N} images done", flush=True)

np.save(f"{OUT}/gaf_feats.npy", gaf_feats)
np.save(f"{OUT}/rp_feats.npy", rp_feats)

# save a few example full-res images for inspection
example_imgs = {}
for i in [0, 1, 2]:
    example_imgs[f"gaf_{i}"] = gaf(z_filled[i])
    example_imgs[f"rp_{i}"] = rp(z_filled[i])
np.savez(f"{OUT}/example_images.npz", **example_imgs)

print("STEP 5: clustering image representations (PCA->GMM, 2 clusters) and computing kappa vs TT-based GMM labels ...", flush=True)

def cluster_and_kappa(feats, name):
    pca = PCA(n_components=20, random_state=42)
    z_pca = pca.fit_transform(feats)
    gmm_img = GaussianMixture(n_components=2, random_state=42, n_init=5)
    img_labels_raw = gmm_img.fit_predict(z_pca)

    # align cluster identity to System1/System2 by majority vote with ground-truth labels
    gt_bin = (labels_sample == "System2").astype(int)
    # try both polarity assignments, pick the one maximizing agreement
    agree0 = (img_labels_raw == gt_bin).mean()
    agree1 = (img_labels_raw == (1 - gt_bin)).mean()
    if agree1 > agree0:
        img_labels_raw = 1 - img_labels_raw

    kappa = cohen_kappa_score(gt_bin, img_labels_raw)
    acc = (img_labels_raw == gt_bin).mean()
    print(f"[{name}] cluster sizes: {np.bincount(img_labels_raw)}, accuracy(aligned)={acc:.3f}, Cohen's kappa={kappa:.4f}", flush=True)
    return kappa, acc

kappa_gaf, acc_gaf = cluster_and_kappa(gaf_feats, "GAF")
kappa_rp, acc_rp = cluster_and_kappa(rp_feats, "RP")
kappa_both, acc_both = cluster_and_kappa(np.hstack([gaf_feats, rp_feats]), "GAF+RP")

THRESH = 0.6
print("\n=== FALSIFICATION TEST (RQ1 kappa threshold = 0.6) ===", flush=True)
for name, k in [("GAF", kappa_gaf), ("RP", kappa_rp), ("GAF+RP", kappa_both)]:
    verdict = "PASS (gercek uyum var)" if k >= THRESH else "FAIL (hipotez reddedilir / falsifiye)"
    print(f"{name}: kappa={k:.4f} -> {verdict}", flush=True)

print("DONE STEP4-5", flush=True)
