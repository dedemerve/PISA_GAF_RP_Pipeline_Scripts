import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import cohen_kappa_score

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

print("Loading full-population masked TT matrix for item-level thresholds ...", flush=True)
tt_full = np.load(f"{OUT}/tt_masked_keep.npy")   # (591885, 605)

print("Computing per-item NT-ratio threshold = 10% of item mean valid TT (Wise & Kong-style proxy) ...", flush=True)
with np.errstate(invalid='ignore'):
    item_mean = np.nanmean(tt_full, axis=0)   # (605,)
item_threshold = 0.10 * item_mean             # recorded TT units
np.save(f"{OUT}/item_thresholds_ntratio.npy", item_threshold)
print("Item threshold stats (recorded TT units): min=%.1f median=%.1f max=%.1f" %
      (np.nanmin(item_threshold), np.nanmedian(item_threshold), np.nanmax(item_threshold)), flush=True)

def rapid_guesser_labels(tt_matrix, item_thr, rgr_cutoff=0.10):
    """tt_matrix: (N, n_items) with NaN = not administered. Returns binary RapidGuesser label per student."""
    valid = ~np.isnan(tt_matrix)
    # NT ratio = RT / threshold ; rapid guess if NT < 1  <=>  RT < threshold
    rapid = valid & (tt_matrix < item_thr[None, :])
    n_valid = valid.sum(axis=1)
    n_rapid = rapid.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        rgr = np.where(n_valid > 0, n_rapid / np.maximum(n_valid, 1), np.nan)
    label_bin = (rgr > rgr_cutoff).astype(float)
    label_bin[n_valid == 0] = np.nan
    return rgr, label_bin

print("STEP A: full-population rapid-guesser labels (for reference / reporting only) ...", flush=True)
rgr_full, lab_full = rapid_guesser_labels(tt_full, item_threshold)
valid_mask_full = ~np.isnan(lab_full)
print("Full population (n=%d): RapidGuesser=%d (%.1f%%), Normal=%d (%.1f%%)" % (
    valid_mask_full.sum(),
    (lab_full[valid_mask_full] == 1).sum(), 100*(lab_full[valid_mask_full]==1).mean(),
    (lab_full[valid_mask_full] == 0).sum(), 100*(lab_full[valid_mask_full]==0).mean()
), flush=True)
np.save(f"{OUT}/rgr_full.npy", rgr_full)
np.save(f"{OUT}/label_full_rapidguesser.npy", lab_full)

print("\nSTEP B: pilot-sample rapid-guesser labels (PADDED pipeline's tt_sample, N=1500) ...", flush=True)
tt_sample = np.load(f"{OUT}/tt_sample.npy")   # (1500, 605)
rgr_pad, lab_pad = rapid_guesser_labels(tt_sample, item_threshold)
print("Pilot sample: RapidGuesser=%d, Normal=%d (of %d)" % (
    (lab_pad == 1).sum(), (lab_pad == 0).sum(), len(lab_pad)), flush=True)

gaf_feats = np.load(f"{OUT}/gaf_feats.npy")
rp_feats = np.load(f"{OUT}/rp_feats.npy")

def cluster_and_kappa(feats, gt_bin, name):
    pca = PCA(n_components=20, random_state=42)
    zp = pca.fit_transform(feats)
    gmm_img = GaussianMixture(n_components=2, random_state=42, n_init=5)
    raw = gmm_img.fit_predict(zp)
    agree0 = (raw == gt_bin).mean()
    agree1 = (raw == (1 - gt_bin)).mean()
    if agree1 > agree0:
        raw = 1 - raw
    kappa = cohen_kappa_score(gt_bin, raw)
    acc = (raw == gt_bin).mean()
    print(f"[{name}] cluster sizes: {np.bincount(raw)}, accuracy(aligned)={acc:.3f}, Cohen's kappa={kappa:.4f}", flush=True)
    return kappa

gt_pad = lab_pad.astype(int)
print("\n=== PADDED pipeline vs NT-ratio rapid-guesser label ===", flush=True)
k1 = cluster_and_kappa(gaf_feats, gt_pad, "GAF (padded)")
k2 = cluster_and_kappa(rp_feats, gt_pad, "RP (padded)")
k3 = cluster_and_kappa(np.hstack([gaf_feats, rp_feats]), gt_pad, "GAF+RP (padded)")

print("\nSTEP C: no-padding pipeline vs NT-ratio label ...", flush=True)
gaf_feats_np = np.load(f"{OUT}/gaf_feats_nopad.npy")
rp_feats_np = np.load(f"{OUT}/rp_feats_nopad.npy")
# the no-pad pipeline kept all 1500 students (>=5 valid items threshold, 1500/1500 kept) -> same order as tt_sample
gt_nopad = gt_pad.copy()
print("=== NO-PADDING pipeline vs NT-ratio rapid-guesser label ===", flush=True)
k4 = cluster_and_kappa(gaf_feats_np, gt_nopad, "GAF (no-pad)")
k5 = cluster_and_kappa(rp_feats_np, gt_nopad, "RP (no-pad)")
k6 = cluster_and_kappa(np.hstack([gaf_feats_np, rp_feats_np]), gt_nopad, "GAF+RP (no-pad)")

THRESH = 0.6
print("\n=== FALSIFICATION TEST vs NT-RATIO RAPID-GUESSER LABEL (threshold=0.6) ===", flush=True)
for name, k in [("GAF padded", k1), ("RP padded", k2), ("GAF+RP padded", k3),
                ("GAF no-pad", k4), ("RP no-pad", k5), ("GAF+RP no-pad", k6)]:
    verdict = "PASS" if k >= THRESH else "FAIL (falsifiye)"
    print(f"{name}: kappa={k:.4f} -> {verdict}", flush=True)
print("DONE", flush=True)
