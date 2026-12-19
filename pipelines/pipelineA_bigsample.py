import numpy as np, json

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"
N_TARGET = 8000
SEED = 123

print("Loading full population TT matrix + NT-ratio labels ...", flush=True)
tt_full = np.load(f"{OUT}/tt_masked_keep.npy")          # (591885, 605)
lab_full = np.load(f"{OUT}/label_full_rapidguesser.npy")  # float, NaN or 0/1
with open(f"{OUT}/tt_cols_order.json") as f:
    tt_cols = json.load(f)

valid = ~np.isnan(lab_full)
idx_valid = np.where(valid)[0]
y_valid = lab_full[idx_valid].astype(int)
print(f"Valid-labeled students: {len(idx_valid)}  (RapidGuesser={y_valid.sum()}, Normal={(y_valid==0).sum()})", flush=True)

rng = np.random.default_rng(SEED)
pos_idx = idx_valid[y_valid == 1]
neg_idx = idx_valid[y_valid == 0]
pos_rate = len(pos_idx) / len(idx_valid)
n_pos = int(round(N_TARGET * pos_rate))
n_neg = N_TARGET - n_pos
sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
sel_neg = rng.choice(neg_idx, size=n_neg, replace=False)
sel = np.concatenate([sel_pos, sel_neg])
rng.shuffle(sel)
print(f"Stratified sample: N={len(sel)}, RapidGuesser={n_pos} ({n_pos/len(sel)*100:.1f}%), Normal={n_neg} ({n_neg/len(sel)*100:.1f}%)", flush=True)

tt_big = tt_full[sel].astype(np.float32)   # (8000, 605)
y_big = lab_full[sel].astype(int)
np.save(f"{OUT}/tt_big.npy", tt_big)
np.save(f"{OUT}/y_big.npy", y_big)
np.save(f"{OUT}/sel_idx_big.npy", sel)

# ---------- PADDED GAF/RP (40x40) ----------
item_mean = np.nanmean(tt_big, axis=0)
item_std = np.nanstd(tt_big, axis=0)
item_std[item_std == 0] = 1.0
z = (tt_big - item_mean) / item_std
mask = np.isnan(z)
z_filled = np.where(mask, 0.0, z)
z_filled = np.clip(z_filled, -4, 4)
print("Padded-version missing rate: %.3f" % mask.mean(), flush=True)

def to_unit(x):
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-9:
        return np.zeros_like(x)
    return 2 * (x - mn) / (mx - mn) - 1

def gaf(x):
    xs = np.clip(to_unit(x).astype(np.float64), -1, 1)
    phi = np.arccos(xs)
    return np.cos(phi[:, None] + phi[None, :])

def rp(x, eps_frac=0.1):
    d = np.abs(x[:, None] - x[None, :])
    eps = eps_frac * (d.max() - d.min() + 1e-9)
    return (d <= eps).astype(np.float32)

def downsample(img, size):
    n = img.shape[0]
    idx = np.linspace(0, n, size + 1).astype(int)
    out = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            block = img[idx[i]:idx[i+1], idx[j]:idx[j+1]]
            out[i, j] = block.mean() if block.size else 0.0
    return out

N = tt_big.shape[0]
print(f"Generating PADDED GAF/RP images for N={N} students (40x40) ...", flush=True)
gaf_feats_big = np.zeros((N, 40*40), dtype=np.float32)
rp_feats_big = np.zeros((N, 40*40), dtype=np.float32)
for i in range(N):
    gaf_feats_big[i] = downsample(gaf(z_filled[i]), 40).ravel()
    rp_feats_big[i] = downsample(rp(z_filled[i]), 40).ravel()
    if (i+1) % 1000 == 0:
        print(f"  padded {i+1}/{N}", flush=True)
np.save(f"{OUT}/gaf_feats_big.npy", gaf_feats_big)
np.save(f"{OUT}/rp_feats_big.npy", rp_feats_big)

# ---------- NO-PAD GAF/RP (64x64, real items only, resized) ----------
def resample_to_fixed(x, target_len=64):
    n = len(x)
    if n == 1:
        return np.full(target_len, x[0], dtype=np.float64)
    xp = np.linspace(0, 1, n)
    xq = np.linspace(0, 1, target_len)
    return np.interp(xq, xp, x)

valid_counts = (~np.isnan(tt_big)).sum(axis=1)
keep_np = valid_counts >= 5
print(f"No-pad: students kept (>=5 real items): {keep_np.sum()}/{N}", flush=True)

gaf_feats_np_big = np.zeros((keep_np.sum(), 64*64), dtype=np.float32)
rp_feats_np_big = np.zeros((keep_np.sum(), 64*64), dtype=np.float32)
y_np_big = y_big[keep_np]
rows = tt_big[keep_np]
for i in range(rows.shape[0]):
    row = rows[i]
    real_vals = row[~np.isnan(row)]
    lv = np.log1p(real_vals)
    lv = (lv - lv.mean()) / (lv.std() + 1e-9)
    seq = resample_to_fixed(lv, 64)
    gaf_feats_np_big[i] = gaf(seq).ravel()
    rp_feats_np_big[i] = rp(seq).ravel()
    if (i+1) % 1000 == 0:
        print(f"  no-pad {i+1}/{rows.shape[0]}", flush=True)
np.save(f"{OUT}/gaf_feats_nopad_big.npy", gaf_feats_np_big)
np.save(f"{OUT}/rp_feats_nopad_big.npy", rp_feats_np_big)
np.save(f"{OUT}/y_nopad_big.npy", y_np_big)

print("DONE pipelineA", flush=True)
