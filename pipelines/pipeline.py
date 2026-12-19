import sys, json
import numpy as np
import pyreadstat

PATH = "/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/CY08MSP_STU_COG.SAV"
OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"
SAMPLE_N = 1500
SEED = 42
MISSING_CODES = {99999996.0, 99999997.0, 99999998.0, 99999999.0}

print("STEP 0: reading metadata to get TT column order (file/test order) ...", flush=True)
_, meta = pyreadstat.read_sav(PATH, metadataonly=True)
labels = meta.column_names_to_labels
all_cols = meta.column_names
tt_cols = [c for c in all_cols if labels.get(c) and 'Total Timing' in labels[c]]
print("TT columns found:", len(tt_cols), flush=True)

print("STEP 1: reading CNTSTUID + TT columns for full file (float32) ...", flush=True)
usecols = ['CNTSTUID'] + tt_cols
df, meta2 = pyreadstat.read_sav(PATH, usecols=usecols)
print("Loaded shape:", df.shape, flush=True)

tt_raw = df[tt_cols].to_numpy()
tt_raw_mask_missing = np.isin(tt_raw, list(MISSING_CODES)) | np.isnan(tt_raw)
tt = tt_raw.astype(np.float32)
tt_masked = np.where(tt_raw_mask_missing, np.nan, tt)

n_students = tt_masked.shape[0]
n_items = tt_masked.shape[1]
print(f"n_students={n_students}, n_items={n_items}", flush=True)

print("STEP 2: per-student summary features (mean, std of valid TT, log1p) for GMM ...", flush=True)
with np.errstate(invalid='ignore'):
    valid_counts = np.sum(~np.isnan(tt_masked), axis=1)
    mean_tt = np.nanmean(tt_masked, axis=1)
    std_tt = np.nanstd(tt_masked, axis=1)

keep = valid_counts >= 5
print("Students with >=5 valid TT items:", keep.sum(), "of", n_students, flush=True)

log_mean = np.log1p(mean_tt[keep])
log_std = np.log1p(std_tt[keep])
feat = np.column_stack([log_mean, log_std])
feat = (feat - feat.mean(axis=0)) / feat.std(axis=0)

from sklearn.mixture import GaussianMixture
gmm = GaussianMixture(n_components=2, random_state=SEED, n_init=5)
gmm_labels_all = gmm.fit_predict(feat)

# label 0/1 -> System1 (fast) = lower mean log_mean cluster center; System2 (slow) = higher
centers = [log_mean[gmm_labels_all == k].mean() for k in (0, 1)]
system2_cluster = int(np.argmax(centers))
sys_label_all = np.where(gmm_labels_all == system2_cluster, "System2", "System1")

cnt_ids_keep = df['CNTSTUID'].to_numpy()[keep]
print("GMM cluster sizes:", {l: int((sys_label_all == l).sum()) for l in ["System1", "System2"]}, flush=True)

np.save(f"{OUT}/gmm_labels_all.npy", sys_label_all)
np.save(f"{OUT}/cnt_ids_keep.npy", cnt_ids_keep)
np.save(f"{OUT}/tt_masked_keep.npy", tt_masked[keep].astype(np.float32))

print("STEP 2 done. Saved full-population GMM labels:", sys_label_all.shape, flush=True)

print("STEP 3: drawing pilot sample of", SAMPLE_N, "students for GAF/RP imaging ...", flush=True)
rng = np.random.default_rng(SEED)
idx_pool = np.arange(tt_masked[keep].shape[0])
sample_idx = rng.choice(idx_pool, size=min(SAMPLE_N, idx_pool.shape[0]), replace=False)

tt_sample = tt_masked[keep][sample_idx]          # (SAMPLE_N, n_items)
labels_sample = sys_label_all[sample_idx]        # (SAMPLE_N,)
ids_sample = cnt_ids_keep[sample_idx]

np.save(f"{OUT}/tt_sample.npy", tt_sample)
np.save(f"{OUT}/labels_sample.npy", labels_sample)
np.save(f"{OUT}/ids_sample.npy", ids_sample)
with open(f"{OUT}/tt_cols_order.json", "w") as f:
    json.dump(tt_cols, f)

print("Pilot sample saved:", tt_sample.shape, flush=True)
print("DONE STEP0-3", flush=True)
