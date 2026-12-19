"""
Stage 3 (richer baseline) + Stage 4 (threshold sensitivity) additions requested after the
Stage 1 reproducibility audit. Does NOT modify any existing raw data, pipeline script, or
derived_outputs file from the original 18-script chain. All new outputs are written to a
new, dated, versioned folder:

    derived_outputs/audit_additions_2026-12-16/

Inputs are read (never written) from derived_outputs/GAF_RP_System1System2_pilot/ and from
the raw CY08MSP_STU_COG.SAV. Input hashes are recorded separately in
00_provenance_inputs.txt before this script runs.

Two independent additions, kept in separate result blocks so they are not conflated:

  A) RICHER BASELINE (Stage 3): a logistic-regression baseline using a 7-feature summary of
     each student's response-time distribution (mean, SD, median, Q25, valid-item count,
     and item-relative speed mean/SD), under the SAME StratifiedKFold(5, shuffle=True,
     random_state=42) split used by every other model in this study, with ALL
     population-referenced statistics (item means for the item-relative features, and the
     StandardScaler) fit on the training fold only. This directly extends, not replaces,
     the original 2-feature mean/SD baseline, which is re-reported alongside it for
     comparison.

     Explicit note on the "recompute the labeling rule" confound: the current
     rapid-guessing label is itself a function of (response time / item mean). The
     item-relative features below summarize the SAME ratio continuously (mean/SD across a
     student's items) rather than thresholding it at 10% and counting flagged items, so they
     are correlated with, but not a direct recomputation of, the label-construction rule.
     This is disclosed, not hidden: any performance gain from this richer baseline over the
     2-feature baseline is easier to achieve than a gain from GAF/RP imaging, precisely
     because some of its features are closer to the label's own construction.

  B) THRESHOLD SENSITIVITY (Stage 4): three label variants compared on the SAME N=8,000
     students and SAME 605-item analytic population:
       - ORIGINAL: 10% of each item's mean response time, no cap (as used throughout the
         paper).
       - MEDIAN-based: 10% of each item's MEDIAN response time, no cap (more robust to
         outlier-slow item means).
       - Capped mean: 10% of each item's mean response time, capped at 10,000 recorded
         TT units. The TT unit has not been independently verified, so this is not
         established as Wise & Ma's ten-second NT10 cap.
     For each variant: population-level prevalence, and an item/student-level comparison
     against the ORIGINAL label (Cohen's kappa, % of students whose binary label flips).
     Then: the ALREADY-TRAINED, FROZEN out-of-fold probability predictions (2-feature
     baseline, richer baseline, CNN-A/B/C -- all trained to predict the ORIGINAL label) are
     re-scored (AUC, kappa@.50) against each alternative label. This is explicitly a
     label-sensitivity ablation on frozen predictions, NOT a retraining under the
     alternative label -- a model's ranking under a label it was never trained for is a
     weaker and different claim than a retrained comparison, and the report must say so.
"""
import numpy as np, json, hashlib
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, cohen_kappa_score

IN_DIR = "/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/derived_outputs/GAF_RP_System1System2_pilot"
OUT_DIR = "/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/derived_outputs/audit_additions_2026-12-16"
SAV_PATH = "/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/CY08MSP_STU_COG.SAV"

tt_big = np.load(f"{IN_DIR}/tt_big.npy")          # (8000, 605), NaN = not administered / missing
y_big = np.load(f"{IN_DIR}/y_big.npy")            # (8000,) int, original rapid-guessing label
oof_baseline = np.load(f"{IN_DIR}/oof_baseline_big.npy")
oof_cnnA = np.load(f"{IN_DIR}/oof_foldwise_CNN-A.npy")
oof_cnnB = np.load(f"{IN_DIR}/oof_foldwise_CNN-B.npy")
oof_cnnC = np.load(f"{IN_DIR}/oof_foldwise_CNN-C.npy")

N = len(y_big)
assert tt_big.shape == (N, 605)
print(f"Loaded N={N}, rapid guessers={int(y_big.sum())} ({y_big.mean()*100:.2f}%)", flush=True)

# ============================================================================
# PART A: RICHER BASELINE
# ============================================================================
print("\n=== PART A: richer baseline (7 features, fold-isolated item-relative terms) ===", flush=True)

valid = ~np.isnan(tt_big)
valid_count = valid.sum(axis=1).astype(np.float64)
with np.errstate(invalid="ignore"):
    mean_tt = np.nanmean(tt_big, axis=1)
    std_tt = np.nanstd(tt_big, axis=1)
    median_tt = np.nanmedian(tt_big, axis=1)
    q25_tt = np.nanpercentile(tt_big, 25, axis=1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_proba_richer = np.zeros(N)
fold_kappas_richer, fold_aucs_richer = [], []
oof_proba_base2 = np.zeros(N)   # re-fit 2-feature baseline under identical fold machinery, for apples-to-apples
fold_kappas_base2, fold_aucs_base2 = [], []

for fold_i, (tr, te) in enumerate(skf.split(tt_big, y_big)):
    # item means computed on TRAINING FOLD ONLY (no test-fold leakage)
    with np.errstate(invalid="ignore"):
        item_mean_train = np.nanmean(tt_big[tr], axis=0)   # (605,)
    item_mean_train_safe = np.where(item_mean_train <= 0, np.nan, item_mean_train)

    ratio = tt_big / item_mean_train_safe[None, :]   # (N, 605), NaN where either side invalid
    with np.errstate(invalid="ignore"):
        item_norm_mean = np.nanmean(ratio, axis=1)
        item_norm_sd = np.nanstd(ratio, axis=1)

    feat_richer = np.column_stack([mean_tt, std_tt, median_tt, q25_tt, valid_count,
                                    item_norm_mean, item_norm_sd])
    feat_base2 = np.column_stack([mean_tt, std_tt])

    for feat, oof_arr, fold_k_list, fold_a_list in (
        (feat_richer, oof_proba_richer, fold_kappas_richer, fold_aucs_richer),
        (feat_base2, oof_proba_base2, fold_kappas_base2, fold_aucs_base2),
    ):
        sc = StandardScaler()
        Xtr = sc.fit_transform(feat[tr])
        Xte = sc.transform(feat[te])
        clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=42)
        clf.fit(Xtr, y_big[tr])
        proba_te = clf.predict_proba(Xte)[:, 1]
        oof_arr[te] = proba_te
        pred_te = (proba_te >= 0.5).astype(int)
        fold_k_list.append(cohen_kappa_score(y_big[te], pred_te))
        try:
            fold_a_list.append(roc_auc_score(y_big[te], proba_te))
        except ValueError:
            fold_a_list.append(np.nan)

pooled_auc_richer = roc_auc_score(y_big, oof_proba_richer)
mean_fold_kappa_richer = float(np.mean(fold_kappas_richer))
pooled_auc_base2 = roc_auc_score(y_big, oof_proba_base2)
mean_fold_kappa_base2 = float(np.mean(fold_kappas_base2))

print(f"[refit 2-feature baseline, same fold machinery] pooled AUC={pooled_auc_base2:.4f}, mean-fold kappa={mean_fold_kappa_base2:.4f}", flush=True)
print(f"[7-feature richer baseline]                      pooled AUC={pooled_auc_richer:.4f}, mean-fold kappa={mean_fold_kappa_richer:.4f}", flush=True)
print(f"[original stored 2-feature OOF, for reference]    pooled AUC={roc_auc_score(y_big, oof_baseline):.4f}", flush=True)

np.save(f"{OUT_DIR}/oof_richer_baseline_7feat.npy", oof_proba_richer)
np.save(f"{OUT_DIR}/oof_base2_refit_same_folds.npy", oof_proba_base2)

partA_results = {
    "n": N,
    "features_richer": ["mean_tt", "std_tt", "median_tt", "q25_tt", "valid_count", "item_norm_mean(train-fold-fit)", "item_norm_sd(train-fold-fit)"],
    "richer_baseline": {"pooled_oof_auc": float(pooled_auc_richer), "mean_fold_kappa": mean_fold_kappa_richer,
                         "fold_kappas": [float(x) for x in fold_kappas_richer], "fold_aucs": [float(x) for x in fold_aucs_richer]},
    "base2_refit_same_folds": {"pooled_oof_auc": float(pooled_auc_base2), "mean_fold_kappa": mean_fold_kappa_base2,
                                "fold_kappas": [float(x) for x in fold_kappas_base2], "fold_aucs": [float(x) for x in fold_aucs_base2]},
    "base2_original_stored_pooled_auc": float(roc_auc_score(y_big, oof_baseline)),
    "cnn_pooled_auc_for_reference": {
        "CNN-A": float(roc_auc_score(y_big, oof_cnnA)),
        "CNN-B": float(roc_auc_score(y_big, oof_cnnB)),
        "CNN-C": float(roc_auc_score(y_big, oof_cnnC)),
    },
    "caveat": "item_norm_mean/sd are continuous summaries of (response/item-mean), the same "
              "ratio the label thresholds at 10%% and counts; they are correlated with, but "
              "not a direct recomputation of, the label-construction rule (no per-item "
              "threshold-and-count feature was included).",
}
with open(f"{OUT_DIR}/partA_richer_baseline_results.json", "w") as f:
    json.dump(partA_results, f, indent=2)

# ============================================================================
# PART B: THRESHOLD / LABEL SENSITIVITY
# ============================================================================
print("\n=== PART B: alternative rapid-guessing threshold rules ===", flush=True)

print("Reading raw SAV to rebuild full analytic population (591,885 x 605) independently ...", flush=True)
import pyreadstat
MISSING_CODES = {99999996.0, 99999997.0, 99999998.0, 99999999.0}
_, meta = pyreadstat.read_sav(SAV_PATH, metadataonly=True)
labels_map = meta.column_names_to_labels
tt_cols = [c for c in meta.column_names if labels_map.get(c) and "Total Timing" in labels_map[c]]
df, _ = pyreadstat.read_sav(SAV_PATH, usecols=["CNTSTUID"] + tt_cols)
tt_raw = df[tt_cols].to_numpy()
mask_missing = np.isin(tt_raw, list(MISSING_CODES)) | np.isnan(tt_raw)
tt_masked = np.where(mask_missing, np.nan, tt_raw).astype(np.float32)
valid_counts_pop = np.sum(~np.isnan(tt_masked), axis=1)
keep_pop = valid_counts_pop >= 5
tt_pop = tt_masked[keep_pop]   # (591885, 605), independent rebuild
print("Analytic population rebuilt:", tt_pop.shape, flush=True)

with open(f"{IN_DIR}/tt_cols_order.json") as f:
    saved_cols_order = json.load(f)
assert saved_cols_order == tt_cols, "Column order mismatch between this rebuild and stored tt_cols_order.json"

is_valid_pop = ~np.isnan(tt_pop)

def label_from_cutoffs(item_cutoffs, name):
    is_rapid = (tt_pop < item_cutoffs[None, :]) & is_valid_pop
    rapid_count = is_rapid.sum(axis=1)
    valid_count_i = is_valid_pop.sum(axis=1)
    rate = rapid_count / valid_count_i
    lab = (rate > 0.10).astype(int)
    n_pos = int(lab.sum())
    print(f"  [{name}] N={len(lab)}  rapid guessers={n_pos} ({n_pos/len(lab)*100:.3f}%)", flush=True)
    return lab

item_mean_pop = np.nanmean(tt_pop, axis=0)
item_median_pop = np.nanmedian(tt_pop, axis=0)

cutoff_original = 0.10 * item_mean_pop                              # as used in the paper
cutoff_median = 0.10 * item_median_pop                              # median-based, outlier-robust
cutoff_nt10 = np.minimum(0.10 * item_mean_pop, 10000.0)             # cap in recorded TT units

lab_original = label_from_cutoffs(cutoff_original, "ORIGINAL (10% of item mean, no cap)")
lab_median = label_from_cutoffs(cutoff_median, "MEDIAN-based (10% of item median, no cap)")
lab_nt10 = label_from_cutoffs(cutoff_nt10, "Capped mean (10% of item mean, capped at 10,000 recorded TT units)")

# sanity: ORIGINAL here must match the saved full-population label exactly (already verified in Stage 1 audit)
saved_full_label = np.load(f"{IN_DIR}/label_full_rapidguesser.npy")
assert np.array_equal(lab_original, saved_full_label.astype(int)), "ORIGINAL label rebuild mismatch!"
print("  [check] ORIGINAL rebuild == stored label_full_rapidguesser.npy: OK", flush=True)

n_items_capped = int((0.10 * item_mean_pop > 10000.0).sum())
print(f"  Items where 10%% of item mean exceeds the 10,000-unit cap: {n_items_capped} of 605", flush=True)

def compare_labels(lab_a, lab_b, name_a, name_b):
    kappa = cohen_kappa_score(lab_a, lab_b)
    pct_changed = float((lab_a != lab_b).mean() * 100)
    print(f"  {name_a} vs {name_b}: kappa={kappa:.4f}, {pct_changed:.3f}% of students relabeled", flush=True)
    return kappa, pct_changed

print("\nAgreement between label variants (full N=591,885 analytic population):", flush=True)
k_med, pct_med = compare_labels(lab_original, lab_median, "ORIGINAL", "MEDIAN-based")
k_nt10, pct_nt10 = compare_labels(lab_original, lab_nt10, "ORIGINAL", "Capped mean (10,000 TT units)")

# ---- Now restrict to the same N=8,000 stratified sample used throughout the paper, and
#      re-score the FROZEN (already trained on ORIGINAL label) OOF predictions against each
#      alternative label. Reconstruct the N=8,000 index set exactly as pipelineA did.
sel_idx_big = None
# sel_idx_big.npy was not copied into the persistent folder; reconstruct deterministically.
rng = np.random.default_rng(123)
lab_full_for_sampling = saved_full_label  # float array with NaN for unlabeled; matches pipelineA's lab_full
valid_lab = ~np.isnan(lab_full_for_sampling)
idx_valid = np.where(valid_lab)[0]
y_valid = lab_full_for_sampling[idx_valid].astype(int)
pos_idx = idx_valid[y_valid == 1]; neg_idx = idx_valid[y_valid == 0]
pos_rate = len(pos_idx) / len(idx_valid)
n_pos = int(round(8000 * pos_rate)); n_neg = 8000 - n_pos
sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
sel_neg = rng.choice(neg_idx, size=n_neg, replace=False)
sel = np.concatenate([sel_pos, sel_neg]); rng.shuffle(sel)
assert np.array_equal(np.sort(y_big), np.sort(lab_full_for_sampling[sel].astype(int))), "resample mismatch"
print(f"\nReconstructed N=8,000 sample index set (seed 123): {len(sel)} students, matches y_big composition: OK", flush=True)

lab_median_8000 = lab_median[sel]
lab_nt10_8000 = lab_nt10[sel]
# y_big itself IS lab_original[sel] by construction; confirm:
assert np.array_equal(y_big, lab_original[sel]), "y_big does not match ORIGINAL label restricted to sample!"
print("  [check] y_big == ORIGINAL label restricted to the N=8,000 sample: OK", flush=True)

print("\nPrevalence within the N=8,000 sample under each label:", flush=True)
for name, lab8000 in [("ORIGINAL", y_big), ("MEDIAN-based", lab_median_8000), ("Capped mean (10,000 TT units)", lab_nt10_8000)]:
    print(f"  {name}: {int(lab8000.sum())} rapid guessers ({lab8000.mean()*100:.2f}%)", flush=True)

print("\nRe-scoring FROZEN out-of-fold predictions (trained on ORIGINAL label) against each "
      "alternative label -- label-sensitivity ablation, NOT a retrain:", flush=True)

models_oof = {
    "Baseline (2-feat, original stored)": oof_baseline,
    "Baseline (2-feat, refit same folds)": oof_proba_base2,
    "Richer baseline (7-feat)": oof_proba_richer,
    "CNN-A": oof_cnnA,
    "CNN-B": oof_cnnB,
    "CNN-C": oof_cnnC,
}

partB_ablation = {}
for mname, proba in models_oof.items():
    row = {}
    for lname, lab8000 in [("ORIGINAL", y_big), ("MEDIAN-based", lab_median_8000), ("Capped mean (10,000 TT units)", lab_nt10_8000)]:
        auc = float(roc_auc_score(lab8000, proba))
        kap = float(cohen_kappa_score(lab8000, (proba >= 0.5).astype(int)))
        row[lname] = {"auc": auc, "kappa_at_.50": kap}
    partB_ablation[mname] = row
    print(f"  [{mname}] " + "  ".join(f"{k}: AUC={v['auc']:.4f} kappa={v['kappa_at_.50']:.4f}" for k, v in row.items()), flush=True)

partB_results = {
    "population_level": {
        "n_analytic_population": int(len(tt_pop)),
        "prevalence": {
            "ORIGINAL": {"n": int(lab_original.sum()), "pct": float(lab_original.mean() * 100)},
            "MEDIAN-based": {"n": int(lab_median.sum()), "pct": float(lab_median.mean() * 100)},
            "Capped mean (10,000 TT units)": {"n": int(lab_nt10.sum()), "pct": float(lab_nt10.mean() * 100)},
        },
        "items_where_mean_cutoff_exceeds_10000_unit_cap": n_items_capped,
        "agreement_vs_ORIGINAL": {
            "MEDIAN-based": {"kappa": float(k_med), "pct_relabeled": pct_med},
            "Capped mean (10,000 TT units)": {"kappa": float(k_nt10), "pct_relabeled": pct_nt10},
        },
    },
    "sample_8000_level": {
        "prevalence": {
            "ORIGINAL": {"n": int(y_big.sum()), "pct": float(y_big.mean() * 100)},
            "MEDIAN-based": {"n": int(lab_median_8000.sum()), "pct": float(lab_median_8000.mean() * 100)},
            "Capped mean (10,000 TT units)": {"n": int(lab_nt10_8000.sum()), "pct": float(lab_nt10_8000.mean() * 100)},
        },
    },
    "frozen_model_ablation_against_alternative_labels": partB_ablation,
    "caveat": "All models above were trained to predict the ORIGINAL label. Scores against "
              "MEDIAN-based and capped-mean labels here measure label-sensitivity of FROZEN "
              "predictions, not performance of a model retrained under those labels.",
}
with open(f"{OUT_DIR}/partB_threshold_sensitivity_results.json", "w") as f:
    json.dump(partB_results, f, indent=2)

np.save(f"{OUT_DIR}/label_median_based_full_population.npy", lab_median.astype(np.int8))
np.save(f"{OUT_DIR}/label_nt10_capped_full_population.npy", lab_nt10.astype(np.int8))

print("\nDONE pipelineI. Outputs written to:", OUT_DIR, flush=True)
